"""
Tests for the managed v2 autotune cache (``autotune_v2()``).

These tests exercise the per-entry on-disk persistence backend in
``flashinfer/autotune_cache.py`` and its wiring inside the AutoTuner:
publish-on-tune, lazy per-entry lookup, environment-hash isolation, and
corrupt-entry tolerance.

No GPU is required — profiling is monkeypatched and inputs are CPU tensors.
"""

import contextlib
import hashlib
import json
from dataclasses import replace

import pytest
import torch

import flashinfer.autotune_cache as autotune_cache_module
from flashinfer.autotune_cache import (
    ManagedAutotuneCache,
    MeasurementPolicy,
    autotune_v2,
    export_autotune_cache,
    install_autotune_cache,
)
from flashinfer.autotuner import (
    AutoTuner,
    TunableRunner,
    TuningConfig,
    autotune,
)

from flashinfer.autotuner.autotuner import OptimizationProfile, StaticDim

from .utils import DummyRunner, reset_autotuner


_OP = "test::autotune_cache_v2"
_CONFIG = TuningConfig()  # no dynamic specs -> a single static profile


def _fresh_process():
    """Simulate a new process: wipe all in-memory state INCLUDING the
    attached managed store and the per-identity store registry (which by
    design survive reset_autotuner)."""
    tuner = reset_autotuner()
    tuner._managed_cache = None
    tuner._managed_stores.clear()
    tuner._managed_decoded.clear()
    return tuner


@pytest.fixture(autouse=True)
def cpu_cuda_capture_guard(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    """Point the managed cache at a fresh temp root and reset the tuner."""
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))
    _fresh_process()
    yield tmp_path
    _fresh_process()


def _install_fake_profile(monkeypatch, times, record_configs=None):
    """Replace GPU profiling with a lookup table; returns the call log.
    Pass a list as *record_configs* to also capture each TuningConfig."""
    calls = []

    def fake_profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        calls.append(tactic)
        if record_configs is not None:
            record_configs.append(tuning_config)
        return float(times[tactic])

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    return calls


def _tune_once(monkeypatch, times, tactics=(0, 1, 2)):
    """Run one tuning pass under the managed cache; return (runner, tactic, calls)."""
    calls = _install_fake_profile(monkeypatch, times)
    inputs = [torch.zeros(8, 16)]
    with autotune_v2():
        runner, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner(tactics)], _CONFIG, inputs
        )
    return runner, tactic, calls


def _entry_files(cache_root):
    return list(cache_root.glob("v2/*/entries/*.json"))


def test_tuning_publishes_one_entry_per_op(cache_root, monkeypatch):
    _, tactic, calls = _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    assert tactic == 1
    assert sorted(t for t in calls if t != -1) == [0, 1, 2]  # each tactic profiled once

    entries = _entry_files(cache_root)
    assert len(entries) == 1
    entry = json.loads(entries[0].read_text())
    assert entry["runner"] == "DummyRunner"
    assert entry["tactic"] == 1
    assert entry["key"].startswith(f"('{_OP}', 'DummyRunner', ")

    # The environment manifest is human-readable alongside the entries.
    manifest_files = list(cache_root.glob("v2/*/manifest.json"))
    assert len(manifest_files) == 1
    manifest = json.loads(manifest_files[0].read_text())
    assert manifest["cache_schema"] == "v2"
    assert "flashinfer_version" in manifest

    # Atomic publication leaves no temp files behind.
    assert list(cache_root.glob("v2/*/entries/*.tmp")) == []


def test_memory_hit_returns_the_descriptor_checked_by_the_blocklist(
    cache_root, monkeypatch
):
    allowed = (9, "allowed-local")
    blocked = (10, "blocked-local")
    resolutions = iter((allowed, blocked))

    class LocalDescriptorRunner(DummyRunner):
        def can_resolve_tactic(self, inputs, tactic):
            return tactic == 1

        def resolve_tactic(self, inputs, tactic):
            return next(resolutions)

    tuner = AutoTuner.get()
    runner = LocalDescriptorRunner((1,))
    inputs = [torch.zeros(8, 16)]
    key = tuner._get_cache_key(_OP, runner, ((8, 16),), _CONFIG, ())
    tuner.profiling_cache[key] = (1, None)
    monkeypatch.setattr(
        tuner._blocklist, "is_blocked", lambda op, name, t: t == blocked
    )

    assert tuner.choose_one(_OP, [runner], _CONFIG, inputs)[1] == allowed
    assert tuner.profiling_cache[key][0] == 1


def test_resolved_descriptor_is_blocklisted_in_every_cache_source(
    cache_root, monkeypatch
):
    monkeypatch.setattr(AutoTuner.get()._blocklist, "is_blocked", lambda *args: False)

    class LocalDescriptorRunner(TunableRunner):
        def can_resolve_tactic(self, inputs, tactic):
            return tactic == 1

        def resolve_tactic(self, inputs, tactic):
            assert tactic == 1
            return (9, "rank-local")

        def get_valid_tactics(self, inputs, profile):
            return [1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    def choose():
        return AutoTuner.get().choose_one(
            _OP, [LocalDescriptorRunner()], _CONFIG, inputs
        )[1]

    def set_blocklist(enabled):
        AutoTuner.get()._blocklist.is_blocked = (
            lambda op, runner, tactic: enabled and tactic == (9, "rank-local")
        )

    inputs = [torch.zeros(8, 16)]
    _install_fake_profile(monkeypatch, times={1: 1.0})
    with autotune_v2():
        assert choose() == (9, "rank-local")

    # A promoted winner must not bypass the resolved-descriptor check.
    set_blocklist(False)
    assert choose() == (9, "rank-local")
    set_blocklist(True)
    assert choose() == -1

    _fresh_process()
    with autotune_v2(mode="replay"):
        set_blocklist(False)
        assert choose() == (9, "rank-local")
        set_blocklist(True)
        assert choose() == -1

    # save_configs exports _file_configs/profiling_cache, not managed winners.
    # Inject the real persisted form through the public legacy-file loader.
    key = AutoTuner._get_cache_key(
        _OP, LocalDescriptorRunner(), ((8, 16),), _CONFIG, ()
    )
    (cache_root / "legacy.json").write_text(
        json.dumps({key.file_key: ["LocalDescriptorRunner", 1]})
    )
    _fresh_process()
    AutoTuner.get().load_configs(str(cache_root / "legacy.json"))
    set_blocklist(False)
    assert choose() == (9, "rank-local")
    set_blocklist(True)
    assert choose() == -1


def test_managed_hit_retains_resolved_local_descriptor(cache_root, monkeypatch):
    remapping = False
    resolved_profiles = []

    class LocalDescriptorRunner(TunableRunner):
        def can_resolve_tactic(self, inputs, tactic):
            return remapping

        def resolve_tactic(self, inputs, tactic):
            assert tactic in (1, (9, "rank-local"))
            return (9, "rank-local")

        def resolve_tactic_for_profile(self, inputs, tactic, profile):
            resolved_profiles.append(profile)
            return self.resolve_tactic(inputs, tactic)

        def get_valid_tactics(self, inputs, profile):
            return [1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    _install_fake_profile(monkeypatch, times={1: 1.0})
    inputs = [torch.zeros(8, 16)]
    with autotune_v2():
        _, tactic = AutoTuner.get().choose_one(
            _OP, [LocalDescriptorRunner()], _CONFIG, inputs
        )
    assert tactic == 1
    remapping = True

    profile = OptimizationProfile([[StaticDim(8), StaticDim(16)]], [None])
    for _ in range(2):
        _fresh_process()
        with autotune_v2(mode="replay"):
            hit, _, tactic, _ = AutoTuner.get().search_cache(
                _OP,
                [LocalDescriptorRunner()],
                profile.get_opt_shapes(),
                _CONFIG,
                inputs,
                validation_profile=profile,
            )
        assert hit
        assert tactic == (9, "rank-local")
        assert all(hit.tactic == 1 for hit in AutoTuner.get()._managed_decoded.values())
    assert resolved_profiles == [profile, profile]
    replica = cache_root / "replica"
    assert install_autotune_cache(export_autotune_cache(), cache_root=replica) == 1
    assert json.loads(_entry_files(replica)[0].read_text())["tactic"] == 1
    entry = json.loads(_entry_files(cache_root)[0].read_text())
    assert entry["tactic"] == 1
    AutoTuner.get().save_configs(str(cache_root / "legacy.json"))

    # The persisted descriptor and its local execution form have distinct
    # blocklist identities; a hit must not bypass the latter.
    AutoTuner.get()._blocklist.is_blocked = lambda op, runner, tactic: tactic == (
        9,
        "rank-local",
    )
    _fresh_process()
    AutoTuner.get()._blocklist.is_blocked = lambda op, runner, tactic: tactic == (
        9,
        "rank-local",
    )
    with autotune_v2(mode="replay"):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [LocalDescriptorRunner()], _CONFIG, inputs
        )
    assert tactic == -1

    _fresh_process()
    AutoTuner.get().load_configs(str(cache_root / "legacy.json"))
    AutoTuner.get()._blocklist.is_blocked = lambda op, runner, tactic: tactic == (
        9,
        "rank-local",
    )
    _, tactic = AutoTuner.get().choose_one(
        _OP, [LocalDescriptorRunner()], _CONFIG, inputs
    )
    assert tactic == -1


def test_fresh_process_reuses_entry_without_profiling(cache_root, monkeypatch):
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})

    # Simulate a new process: wipe all in-memory state.
    _fresh_process()
    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(mode="replay"):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1
    assert calls == []  # served from disk, no profiling


def test_tuning_mode_also_skips_already_tuned_entries(cache_root, monkeypatch):
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})

    _fresh_process()
    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2():
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1
    assert calls == []  # disk hit short-circuits re-profiling during tuning


def test_corrupt_entry_is_a_miss_and_retuned(cache_root, monkeypatch):
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    (entry_file,) = _entry_files(cache_root)
    entry_file.write_text("this is not json")

    _fresh_process()
    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})

    # Lookup-only mode: corrupt entry -> fallback tactic, no crash.
    with autotune_v2(mode="replay"):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == -1
    assert calls == []

    # Tuning mode: corrupt entry -> retune and republish a valid entry.
    _fresh_process()
    with autotune_v2():
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1
    assert sorted(t for t in calls if t != -1) == [0, 1, 2]
    entry = json.loads(entry_file.read_text())
    assert entry["tactic"] == 1


def test_embedded_key_mismatch_is_a_miss(cache_root, monkeypatch):
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    (entry_file,) = _entry_files(cache_root)
    entry = json.loads(entry_file.read_text())
    entry["key"] = "('someone::else', 'DummyRunner', ((8, 16),), ())"
    entry_file.write_text(json.dumps(entry))

    _fresh_process()
    _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(mode="replay"):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == -1


def test_environment_hash_isolates_entries(cache_root, monkeypatch):
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})

    # Same op, "different machine": entries must not be visible.
    monkeypatch.setattr(
        "flashinfer.autotuner._collect_metadata",
        lambda: {"gpu": "NVIDIA Different GPU", "flashinfer_version": "x"},
    )
    _fresh_process()
    _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(mode="replay"):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == -1  # old env's entry is invisible here

    # Both environment directories coexist; neither was deleted.
    with autotune_v2():
        AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)])
    assert len(list(cache_root.glob("v2/*"))) == 2
    assert len(_entry_files(cache_root)) == 2


def test_empty_environment_names_the_environments_it_cannot_reuse(
    cache_root, monkeypatch
):
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    (manifest_file,) = cache_root.glob("v2/*/manifest.json")
    old = json.loads(manifest_file.read_text())
    old_meta = {k: v for k, v in old.items() if k != "cache_schema"}
    warnings = []
    monkeypatch.setattr(autotune_cache_module.logger, "warning", warnings.append)

    # The same deployment after an upgrade: one warning per process.
    monkeypatch.setattr(
        "flashinfer.autotuner._collect_metadata",
        lambda: old_meta | {"flashinfer_version": "99.0.0"},
    )
    _fresh_process()
    for _ in range(2):
        with autotune_v2(mode="replay"):
            pass
    (warning,) = (w for w in warnings if "not reused" in w)
    assert "1 entries from 1 other environment(s)" in warning
    assert f"flashinfer_version: {old['flashinfer_version']} -> 99.0.0" in warning

    # A store that has its own entries says nothing.
    warnings.clear()
    monkeypatch.setattr("flashinfer.autotuner._collect_metadata", lambda: old_meta)
    _fresh_process()
    with autotune_v2(mode="replay"):
        pass
    assert not [w for w in warnings if "not reused" in w]


def test_compound_tuple_tactic_roundtrip(cache_root, monkeypatch):
    tactics = ((128, (1, 2)), (256, (2, 1)))
    times = {tactics[0]: 2.0, tactics[1]: 1.0}
    _, tactic, _ = _tune_once(monkeypatch, times, tactics=tactics)
    assert tactic == (256, (2, 1))

    _fresh_process()
    _install_fake_profile(monkeypatch, times)
    with autotune_v2(mode="replay"):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner(tactics)], _CONFIG, [torch.zeros(8, 16)]
        )
    # Tuples survive the JSON round-trip as tuples (not lists).
    assert tactic == (256, (2, 1))
    assert isinstance(tactic, tuple)


def test_publish_failure_does_not_break_tuning(cache_root, monkeypatch):
    def broken_replace(src, dst):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(autotune_cache_module.os, "replace", broken_replace)
    _, tactic, _ = _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    assert tactic == 1  # tuning result still usable in-process
    assert _entry_files(cache_root) == []


def test_legacy_v1_path_does_not_create_v2_dirs(cache_root, monkeypatch, tmp_path):
    _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    v1_path = tmp_path / "legacy_configs.json"  # PathLike: works as before
    with autotune(True, cache=v1_path):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1
    assert v1_path.is_file()  # v1 behavior unchanged
    assert list(cache_root.glob("v2")) == []  # no managed dirs created


def test_lookup_negative_memo_and_publish_clears_it(cache_root):
    cache = ManagedAutotuneCache(manifest={"gpu": "test"})
    key = "('op', 'Runner', ((1,),), ())"
    assert cache.lookup(key) is None
    assert key in cache._missing
    cache.publish(key, "Runner", 7)
    assert cache.lookup(key) == ("Runner", 7, None)


def test_explicit_root_directory(cache_root, monkeypatch, tmp_path):
    """root=<dir> relocates the store; entries land below it, not the default."""
    custom_root = tmp_path / "explicit" / "fi-autotune"
    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(cache_root=str(custom_root)):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1
    assert len(list(custom_root.glob("v2/*/entries/*.json"))) == 1
    assert _entry_files(cache_root) == []  # default root untouched

    # A fresh process pointing at the same root reuses the entry.
    _fresh_process()
    calls.clear()
    with autotune_v2(mode="replay", cache_root=custom_root):  # os.PathLike form
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1
    assert calls == []


def test_persist_false_disables_disk(cache_root, monkeypatch):
    """persistent_cache=False tunes normally but touches no filesystem."""
    _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(persistent_cache=False):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1
    assert list(cache_root.glob("v2")) == []


def test_v2_disk_entries_cannot_leak_into_v1_file(cache_root, monkeypatch, tmp_path):
    """No mixing by construction: winners tuned inside a v2 context belong
    to the v2 identity (its store partition + its store on disk), so a
    nested v1 save_configs can never write them — or any v2-store entry —
    into the user's v1 JSON file."""
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})  # _OP -> v2 disk

    # Fresh "process": _OP is served from the v2 store, then a nested v1
    # context tunes a different op and saves its own file.
    _fresh_process()
    _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    v1_path = tmp_path / "user.json"
    other_op = "test::v1_only_op"
    with autotune_v2(mode="replay"):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
        assert tactic == 1  # served from the v2 store
        with autotune(True, cache=str(v1_path)):
            AutoTuner.get().choose_one(
                other_op, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
            )
    keys = [k for k in json.loads(v1_path.read_text()) if not k.startswith("_")]
    # The nested tuning ran under the v2 context's identity (its policy
    # governed the measurement), so its winner persists in the v2 store,
    # not the v1 file.
    assert not any(other_op in k for k in keys)
    assert not any(_OP in k for k in keys)  # v2-store entry never leaked in
    assert any(
        other_op in json.loads(e.read_text())["key"] for e in _entry_files(cache_root)
    )


def test_serving_after_context_exit_reuses_entries(cache_root, monkeypatch):
    """Attach semantics, sglang pattern: a fresh process re-enters the
    tuning context with a warm cache (nothing to profile), then serves
    OUTSIDE any context — lookups must still hit the on-disk entries."""
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})

    _fresh_process()
    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2():  # warm cache: disk hit, no profiling
        AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)])
    # Serving outside any context (how vLLM/sglang actually run).
    _, tactic = AutoTuner.get().choose_one(
        _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
    )
    assert tactic == 1
    assert calls == []


def test_hydrate_only_context_enables_reuse(cache_root, monkeypatch):
    """vLLM pattern: mode="replay" + persistent_cache=True is a pure
    hydrate step; serving outside the context reuses tuned winners."""
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})

    _fresh_process()
    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(mode="replay"):
        pass  # attach only; no calls inside
    _, tactic = AutoTuner.get().choose_one(
        _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
    )
    assert tactic == 1
    assert calls == []


def test_attach_is_idempotent_and_root_switch_replaces(cache_root, tmp_path):
    tuner = AutoTuner.get()
    with autotune_v2():
        first = tuner._managed_cache
        assert first is not None
    assert tuner._managed_cache is first  # stays attached after exit
    with autotune_v2():  # same (default) root: same store, memos kept
        assert tuner._managed_cache is first
    other_root = tmp_path / "other"
    with autotune_v2(cache_root=other_root):
        assert tuner._managed_cache is not first
        assert tuner._managed_cache.root == other_root


def test_entry_failure_does_not_leak_tuning_mode(cache_root):
    """An exception while entering the delegated autotune() context must
    not leave tuning mode active (the store attach is ambient by design)."""
    tuner = AutoTuner.get()
    # Mixed int/str buckets raise TypeError inside the context setup.
    with (
        pytest.raises(TypeError),
        autotune_v2(tuning_buckets=(64, "128")),
    ):
        pass
    assert tuner.is_tuning_mode is False


def test_measure_policy_overrides_profiling_config(cache_root, monkeypatch):
    """MeasurementPolicy forces cuda_graph/cold_l2 during profiling; None
    fields inherit the op's TuningConfig."""
    seen = []
    _install_fake_profile(
        monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0}, record_configs=seen
    )
    # The op's own config has both flags False (TuningConfig defaults).
    with autotune_v2(measurement_policy=MeasurementPolicy(execution_mode="cuda_graph")):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1
    assert seen and all(c.use_cuda_graph is True for c in seen)
    assert all(c.use_cold_l2_cache is False for c in seen)  # inherited

    _fresh_process()
    seen2 = []
    _install_fake_profile(
        monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0}, record_configs=seen2
    )
    with autotune_v2(
        persistent_cache=False, measurement_policy=MeasurementPolicy(cold_l2=True)
    ):
        AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)])
    assert seen2 and all(c.use_cold_l2_cache is True for c in seen2)
    assert all(c.use_cuda_graph is False for c in seen2)  # inherited

    # Outside any policy context the original config is used untouched.
    _fresh_process()
    seen3 = []
    _install_fake_profile(
        monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0}, record_configs=seen3
    )
    with autotune_v2(persistent_cache=False):
        AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)])
    assert seen3 and all(c is _CONFIG for c in seen3)


def test_measure_policy_isolates_store_identity(cache_root, monkeypatch):
    """Entries tuned under different measurement policies live in different
    environment directories and never overwrite each other."""
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})  # default policy
    assert len(list(cache_root.glob("v2/*"))) == 1

    _fresh_process()
    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    policy = MeasurementPolicy(execution_mode="cuda_graph", cold_l2=True)
    with autotune_v2(measurement_policy=policy):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1
    assert sorted(t for t in calls if t != -1) == [
        0,
        1,
        2,
    ]  # default-policy entry was NOT visible here
    assert len(list(cache_root.glob("v2/*"))) == 2  # two env dirs coexist
    assert len(_entry_files(cache_root)) == 2

    # The policy is recorded, human-readable, in the manifest.
    manifests = [
        json.loads(p.read_text()) for p in cache_root.glob("v2/*/manifest.json")
    ]
    assert any(m.get("measure_execution_mode") == "cuda_graph" for m in manifests)
    assert any("measure_execution_mode" not in m for m in manifests)


def test_measure_policy_attach_carries_to_serving(cache_root, monkeypatch):
    """A consuming process attaches with the same policy and reuses the
    policy-tuned entries after the context exits."""
    policy = MeasurementPolicy(execution_mode="cuda_graph")
    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(measurement_policy=policy):
        AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)])

    _fresh_process()
    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(mode="replay", measurement_policy=policy):
        pass  # hydrate with the matching policy
    _, tactic = AutoTuner.get().choose_one(
        _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
    )
    assert tactic == 1
    assert calls == []

    # Hydrating WITHOUT the policy points at the default-policy directory:
    # the policy-tuned entry is invisible there.
    _fresh_process()
    _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(mode="replay"):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == -1


def test_measure_policy_timer_validation(cache_root):
    with pytest.raises(ValueError, match="timer"):
        MeasurementPolicy(_timer="bogus")
    # All supported timers construct, and explicit ones are identity-bearing.
    for timer in ("auto", "cupti", "events", "events_no_delay"):
        policy = MeasurementPolicy(_timer=timer)
        fields = policy.manifest_fields()
        assert ("measure_timer" in fields) == (timer != "auto")


def test_measure_policy_execution_mode_resolution(cache_root):
    """execution_mode is the primary axis; cuda_graph is derived, not a field."""
    g = MeasurementPolicy(execution_mode="cuda_graph")
    assert g.use_cuda_graph is True  # derived property
    assert g.timer == "events"  # host-excluded implementation, auto-selected
    assert g.manifest_fields()["measure_execution_mode"] == "cuda_graph"

    e = MeasurementPolicy(execution_mode="eager")
    assert e.use_cuda_graph is False
    assert e.timer == "events_no_delay"
    assert e.manifest_fields()["measure_execution_mode"] == "eager"

    unset = MeasurementPolicy()
    assert unset.execution_mode == "auto"  # explicit library-decides default
    assert unset.use_cuda_graph is None  # auto: inherit each op's TuningConfig
    assert unset.timer == "events"  # auto: today's host-excluded resolution

    # Expert timer override within an execution mode, when not contradictory.
    assert MeasurementPolicy(execution_mode="eager", _timer="events").timer == "events"
    assert (
        MeasurementPolicy(execution_mode="cuda_graph", _timer="cupti").timer == "cupti"
    )

    # Contradictions / removed knobs are loud errors, never silent.
    with pytest.raises(ValueError, match="cupti"):
        MeasurementPolicy(execution_mode="eager", _timer="cupti")
    with pytest.raises(ValueError, match="execution_mode"):
        MeasurementPolicy(execution_mode="bogus")


def test_measure_policy_timer_in_manifest(cache_root, monkeypatch):
    """An explicit timer is part of the store's environment identity."""
    _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(measurement_policy=MeasurementPolicy(_timer="cupti")):
        AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)])
    manifests = [
        json.loads(p.read_text()) for p in cache_root.glob("v2/*/manifest.json")
    ]
    assert any(m.get("measure_timer") == "cupti" for m in manifests)


def test_measure_policy_all_none_is_default_identity(cache_root, monkeypatch):
    """A MeasurementPolicy with all-None fields does not fragment the store."""
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    _fresh_process()
    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(mode="replay", measurement_policy=MeasurementPolicy()):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1  # same env dir as the default-policy tuning
    assert calls == []


def test_alternating_identities_keep_per_identity_memo(cache_root, monkeypatch):
    """Switching between store identities must not cross-serve AND must not
    re-read disk: the decode memo is keyed by identity, so store A's winner
    survives a detour through store B and is served from memory (not disk)
    on return — codex round-4: alternating graph/eager regions stay pure
    in-memory after hydrate."""
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    _fresh_process()
    _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})

    # Region under store A (default identity): hydrates A's winner into memo.
    with autotune_v2(mode="replay"):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1

    # Detour through store B (eager identity): empty env -> miss, and it must
    # NOT drop store A's memo.
    with autotune_v2(
        mode="replay", measurement_policy=MeasurementPolicy(execution_mode="eager")
    ):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == -1  # B is empty: miss, never A's winner (no cross-serve)

    # Delete A's on-disk entry, then return to A: the winner must still be
    # served -- proving it came from the retained memo, not a disk re-read.
    for f in _entry_files(cache_root):
        f.unlink()
    with autotune_v2(mode="replay"):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1  # pure-memory replay; disk was deleted


def test_policy_switch_reprofiles_in_process(cache_root, monkeypatch):
    """P1 (codex review): winners tuned under one measurement policy must not
    short-circuit tuning under another in the same process — the in-memory
    winner cache is partitioned by measurement identity, not just the disk."""
    calls = []

    def fake_profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        policy = self._effective_measure_policy
        mode = policy.execution_mode if policy is not None else "auto"
        calls.append((mode, tactic))
        # Under eager measurement tactic 1 wins; otherwise tactic 0 wins.
        times = {0: 1.0, 1: 2.0, 2: 3.0}
        if mode == "eager":
            times = {0: 2.0, 1: 1.0, 2: 3.0}
        return times[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    inputs = [torch.zeros(8, 16)]

    with autotune_v2():
        _, tactic = AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, inputs)
    assert tactic == 0

    with autotune_v2(measurement_policy=MeasurementPolicy(execution_mode="eager")):
        _, tactic = AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, inputs)
    assert tactic == 1  # re-profiled under eager, not served tactic 0 from memory
    assert ("eager", 0) in calls  # eager tuning really ran

    # Both identities published to their own env dirs.
    entries = _entry_files(cache_root)
    assert len(entries) == 2
    assert len({e.parent.parent.name for e in entries}) == 2


def test_persistent_false_context_never_touches_disk(cache_root, monkeypatch):
    """P1 (codex review): persistent_cache=False forbids disk for the context
    even when an ambient store was attached earlier in the process."""
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})  # attaches ambient
    before = {p: p.read_bytes() for p in _entry_files(cache_root)}

    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    other_op = _OP + "::inmem"
    with autotune_v2(persistent_cache=False):
        _, tactic = AutoTuner.get().choose_one(
            other_op, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == 1 and sorted(t for t in calls if t != -1) == [
        0,
        1,
        2,
    ]  # tuned (ambient disk hit forbidden too)

    after = {p: p.read_bytes() for p in _entry_files(cache_root)}
    assert after == before  # no new entries, no rewrites

    # The ambient store still serves outside the context.
    tuner = AutoTuner.get()
    assert tuner._managed_cache is not None
    _, tactic = tuner.choose_one(_OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)])
    assert tactic == 1


def test_nested_v2_context_raises(cache_root):
    """autotune_v2 does not nest: a v2-inside-v2 context is a fail-fast, not a
    silent last-wins that would publish the outer's later work into the inner
    store (codex round-5)."""
    with autotune_v2():  # noqa: SIM117 -- nesting is the behavior under test
        with pytest.raises(RuntimeError, match="nested autotune_v2"):
            with autotune_v2(
                measurement_policy=MeasurementPolicy(execution_mode="eager")
            ):
                pass
    # After the outer exits, a fresh top-level context is fine again.
    with autotune_v2():
        pass


def test_v1_autotune_may_nest_inside_v2(cache_root, monkeypatch):
    """Only v2-in-v2 is forbidden; a plain v1 autotune() inside autotune_v2
    (or vice versa) stays supported."""
    _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2():  # noqa: SIM117 -- v1-inside-v2 nesting is the point
        with autotune(True):  # v1 nested inside v2 -> allowed
            _, tactic = AutoTuner.get().choose_one(
                _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
            )
    assert tactic == 1


def test_default_path_races_and_can_win(cache_root, monkeypatch):
    """Regression guard: (runners[0], -1) always races in v2 contexts, so a
    persisted selection can never be slower than not tuning (#3537/#3622)."""
    calls = _install_fake_profile(monkeypatch, times={-1: 0.5, 0: 1.0, 1: 2.0, 2: 3.0})
    with autotune_v2():
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == -1  # the default beat every tuned tactic
    assert -1 in calls  # and it was actually measured
    (entry,) = _entry_files(cache_root)
    assert json.loads(entry.read_text())["tactic"] == -1

    # Fresh process: the persisted -1 replays with zero profiling.
    _fresh_process()
    calls = _install_fake_profile(monkeypatch, times={-1: 0.5, 0: 1.0})
    with autotune_v2(mode="replay"):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == -1 and calls == []


@pytest.mark.parametrize("storage", ["memory", "managed", "v1_file"])
def test_reordered_runners_race_the_current_default(
    cache_root, monkeypatch, tmp_path, storage
):
    first, second = DummyRunner((0,)), DummyRunnerB((0,))
    inputs = [torch.zeros(8, 16)]
    profiled = []
    v1_path = tmp_path / "reordered_v2.json"

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        profiled.append((runner, tactic))
        if tactic == -1:
            return 0.5 if runner is second else 4.0
        return 2.0 if runner is second else 3.0

    @contextlib.contextmanager
    def tuning_context():
        if storage == "v1_file":
            with (
                autotune(True, cache=str(v1_path)),
                autotune_v2(persistent_cache=False),
            ):
                yield
        else:
            with autotune_v2(persistent_cache=(storage == "managed")):
                yield

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    tuner = AutoTuner.get()
    with tuning_context():
        assert tuner.choose_one(_OP, [first, second], _CONFIG, inputs) == (second, 0)
    assert (second, -1) not in profiled

    if storage != "memory":
        tuner = _fresh_process()
    profiled.clear()
    with tuning_context():
        assert tuner.choose_one(_OP, [second, first], _CONFIG, inputs) == (second, -1)
        assert (second, -1) in profiled
        profiled.clear()
        assert tuner.choose_one(_OP, [second, first], _CONFIG, inputs) == (second, -1)
        assert not profiled

    if storage == "v1_file":
        tuner = _fresh_process()
        profiled.clear()
        with tuning_context():
            assert tuner.choose_one(_OP, [second, first], _CONFIG, inputs) == (
                second,
                -1,
            )
            assert not profiled


def test_v1_selection_does_not_race_default(monkeypatch):
    """Plain autotune() selection stays byte-identical: no -1 candidate."""
    calls = _install_fake_profile(monkeypatch, times={-1: 0.5, 0: 1.0, 1: 2.0, 2: 3.0})
    reset_autotuner()
    with autotune(True):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert -1 not in calls
    assert tactic == 0
    reset_autotuner()


def test_reload_converges_ranks_on_store_state(cache_root, monkeypatch):
    """autotune_v2_reload(): after tuning, dropping in-memory winners makes
    this rank serve the store's canonical entry (simulating another rank's
    later publish winning last-write-wins)."""
    from flashinfer.autotune_cache import autotune_v2_reload

    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})  # local winner: 1
    (entry_file,) = _entry_files(cache_root)
    entry = json.loads(entry_file.read_text())
    entry["tactic"] = 2  # another rank's publish landed last
    entry_file.write_text(json.dumps(entry))

    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    _, tactic = AutoTuner.get().choose_one(
        _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
    )
    assert tactic == 1  # still the locally-measured winner (memoized)

    autotune_v2_reload()
    _, tactic = AutoTuner.get().choose_one(
        _OP, [DummyRunner()], _CONFIG, [torch.zeros(8, 16)]
    )
    assert tactic == 2  # converged on the store's canonical entry
    assert calls == []  # reload never re-profiles


def test_reload_discards_tactic_shortlist_before_retuning(cache_root, monkeypatch):
    """A new tuning pass after reload must not reuse a pre-reload shortlist."""
    from flashinfer.autotune_cache import autotune_v2_reload

    tuner = AutoTuner.get()
    runners, inputs = [DummyRunner()], [torch.zeros(8, 16)]
    _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2():
        assert tuner.rank_tactics(_OP, runners, _CONFIG, inputs, k=2) == [1, 2]

    calls = _install_fake_profile(monkeypatch, times={0: 1.0, 1: 2.0, 2: 3.0})
    with autotune_v2():
        assert tuner.rank_tactics(_OP, runners, _CONFIG, inputs, k=2) == [1, 2]
    assert calls == []

    autotune_v2_reload()
    assert calls == []  # Reload itself does not profile.
    with autotune_v2():
        assert tuner.rank_tactics(_OP, runners, _CONFIG, inputs, k=2) == [0, 1]
    assert calls == [0, 1, 2]


def test_reload_rehydrates_store_into_memory(cache_root, monkeypatch):
    """autotune_v2_reload() bulk re-hydrates the attached store's final
    state at reload time, so post-reload serving is warm from memory (no
    lazy per-key disk reads) and already reflects other ranks' publishes."""
    from flashinfer.autotune_cache import autotune_v2_reload

    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    (entry_file,) = _entry_files(cache_root)
    entry = json.loads(entry_file.read_text())
    entry["tactic"] = 2  # another rank's publish landed last
    entry_file.write_text(json.dumps(entry))

    tuner = AutoTuner.get()
    autotune_v2_reload()
    # The fresh entry is in memory BEFORE any lookup, under the re-marked
    # identity.
    assert [hit[1] for hit in tuner._managed_decoded.values()] == [2]
    assert len(tuner._preloaded_stores) == 1

    # clear_cache also forgets the hydration marker, so a later attach
    # re-preloads instead of skipping.
    tuner.clear_cache()
    assert not tuner._preloaded_stores and not tuner._managed_decoded


def test_manifest_includes_cutlass_dsl_version():
    """The env identity tracks the CuTe-DSL compiler stack: DSL runners'
    tactic spaces are tile configs compiled by it, so entries must not
    survive a DSL upgrade."""
    from flashinfer.autotuner.autotuner import _collect_metadata

    assert _collect_metadata().get("cutlass_dsl_version")


class DummyRunnerB(DummyRunner):
    pass


class DummyRunnerWithExtras(DummyRunner):
    def __init__(self, extras, valid_tactics=(0, 1, 2)):
        super().__init__(valid_tactics)
        self._extras = extras

    def get_cache_key_extras(self, inputs):
        return self._extras


@pytest.mark.parametrize("storage", ["legacy", "managed"])
def test_persisted_winner_requires_candidate_coverage_for_tuning(
    cache_root, monkeypatch, storage
):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner._collect_metadata",
        lambda: {"gpu": "test GPU"},
    )
    path = cache_root / "legacy.json"
    first = DummyRunnerWithExtras(("layout_a",), (0,))
    second = DummyRunnerWithExtras(("layout_b",), (1,))
    third = DummyRunnerWithExtras(("layout_c",), (2,))
    inputs = [torch.zeros(8, 16)]
    calls = _install_fake_profile(monkeypatch, {-1: 3.0, 0: 2.0, 1: 1.0, 2: 0.5})

    def context(tune_mode):
        if storage == "legacy":
            return autotune(tune_mode=tune_mode, cache=str(path))
        return autotune_v2(mode="tune" if tune_mode else "replay")

    with context(True):
        assert AutoTuner.get().choose_one(_OP, [first], _CONFIG, inputs) == (first, 0)
    if storage == "legacy":
        # Legacy two-field JSON entries predate policy and coverage metadata.
        data = json.loads(path.read_text())
        (key,) = (key for key in data if key.startswith(f"('{_OP}', "))
        data[key] = data[key][:2]
        path.write_text(json.dumps(data))

    tuner = _fresh_process()
    calls.clear()
    with context(False):
        assert tuner.choose_one(_OP, [first, second], _CONFIG, inputs) == (first, 0)
    with context(True):
        assert tuner.choose_one(_OP, [first], _CONFIG, inputs) == (first, 0)
        assert calls == []
        winner = tuner.choose_one(_OP, [first, second], _CONFIG, inputs)
        assert [tactic for tactic in calls if tactic != -1] == [0, 1]
        assert winner == (second, 1)

    tuner = _fresh_process()
    calls.clear()
    with context(False):
        assert tuner.choose_one(_OP, [first, second], _CONFIG, inputs) == (second, 1)
    with context(True):
        assert tuner.choose_one(_OP, [second, first], _CONFIG, inputs) == (second, 1)
    assert calls == ([-1, 1, 0] if storage == "managed" else [])

    with context(True):
        assert tuner.choose_one(_OP, [first], _CONFIG, inputs) == (first, 0)
        calls.clear()
        assert tuner.choose_one(_OP, [first, second], _CONFIG, inputs) == (second, 1)
        assert [tactic for tactic in calls if tactic != -1] == [0, 1]

    tuner = _fresh_process()
    calls.clear()
    with context(False):
        assert tuner.choose_one(_OP, [first, second], _CONFIG, inputs) == (second, 1)
    assert calls == []
    with context(True):
        assert tuner.choose_one(_OP, [first, second, third], _CONFIG, inputs) == (
            third,
            2,
        )
        assert [tactic for tactic in calls if tactic != -1] == [0, 1, 2]


def test_runner_reorder_replays_correct_runner(cache_root, monkeypatch):
    """Persisted entries key on the runner class, so reordering the runner
    list across processes replays the winner on the RIGHT runner."""
    times = {0: 2.0, 1: 1.0, 2: 3.0}
    _install_fake_profile(monkeypatch, times)
    inputs = [torch.zeros(8, 16)]
    with autotune_v2():
        runner, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunner((0,)), DummyRunnerB((0, 1, 2))], _CONFIG, inputs
        )
    assert isinstance(runner, DummyRunnerB) and tactic == 1

    _fresh_process()
    calls = _install_fake_profile(monkeypatch, times)
    with autotune_v2(mode="replay"):
        runner, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunnerB((0, 1, 2)), DummyRunner((0,))], _CONFIG, inputs
        )
    assert isinstance(runner, DummyRunnerB) and tactic == 1
    assert calls == []


def test_extras_distinguish_entries(cache_root, monkeypatch):
    """Runner extras are part of the persisted key: same class, different
    extras -> distinct entries (the vllm#43119 key-completeness class)."""
    _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    inputs = [torch.zeros(8, 16)]
    with autotune_v2():
        AutoTuner.get().choose_one(
            _OP, [DummyRunnerWithExtras(("layout_a",))], _CONFIG, inputs
        )
        AutoTuner.get().choose_one(
            _OP, [DummyRunnerWithExtras(("layout_b",))], _CONFIG, inputs
        )
    entries = _entry_files(cache_root)
    assert len(entries) == 2
    keys = {json.loads(e.read_text())["key"] for e in entries}
    assert any("layout_a" in k for k in keys) and any("layout_b" in k for k in keys)


def test_transfer_used_winners_only(cache_root, monkeypatch):
    from flashinfer.tllm_enums import ActivationType

    inputs = [torch.zeros(8, 16)]
    first = DummyRunnerWithExtras((torch.float16,), (0,))
    second = DummyRunnerWithExtras((torch.bfloat16,), (1,))
    third = DummyRunnerWithExtras((torch.float32,), (2,))
    calls = _install_fake_profile(monkeypatch, {-1: 3.0, 0: 2.0, 1: 1.0, 2: 0.5})
    with autotune_v2():
        tuner = AutoTuner.get()
        tuner.choose_one("unrelated", [first], _CONFIG, inputs)
        tuner.choose_one(_OP, [first, second], _CONFIG, inputs)

    tuner = _fresh_process()
    calls.clear()
    with autotune_v2(cache_scope="context"):
        assert tuner.choose_one(_OP, [first, second], _CONFIG, inputs) == (second, 1)
        assert not calls
        # This MoE extra loses its enum identity when serialized.
        moe = DummyRunnerWithExtras((ActivationType.Swiglu,), (0,))
        tuner.choose_one("moe", [moe], _CONFIG, inputs)
        payload = export_autotune_cache()
    calls.clear()
    replica = cache_root / "replica"
    assert install_autotune_cache(payload, cache_root=replica) == 1
    assert install_autotune_cache(payload, cache_root=replica) == 0
    with autotune_v2(cache_root=replica):
        assert tuner.choose_one(_OP, [first, second], _CONFIG, inputs) == (second, 1)
        assert not calls
        assert tuner.choose_one(_OP, [first, second, third], _CONFIG, inputs) == (
            third,
            2,
        )
        assert sorted(t for t in calls if t != -1) == [0, 1, 2]
    alias = cache_root / "alias"
    alias.symlink_to(replica, target_is_directory=True)
    for target in (replica, alias, replica / "v2" / ".."):
        with pytest.raises(RuntimeError, match="before attaching"):
            install_autotune_cache(payload, cache_root=target)


def test_transfer_skips_rejected_current_record_on_alias_hit(cache_root, monkeypatch):
    class AliasRunner(DummyRunnerWithExtras):
        def legacy_cache_key_extras(self, inputs):
            return (("legacy",),)

        def validate_cached_tactic(self, inputs, tactic):
            return tactic == 1

    inputs = [torch.zeros(8, 16)]
    current = AliasRunner(("current",), (0,))
    legacy = AliasRunner(("legacy",), (1,))
    _install_fake_profile(monkeypatch, {-1: 3.0, 0: 2.0, 1: 1.0})
    with autotune_v2():
        tuner = AutoTuner.get()
        for runner, tactic in ((current, 0), (legacy, 1)):
            assert tuner.choose_one(_OP, [runner], _CONFIG, inputs)[1] == tactic

    tuner = _fresh_process()
    monkeypatch.setattr(tuner._blocklist, "is_blocked", lambda op, name, t: t == 0)
    with autotune_v2(mode="replay"):
        assert tuner.choose_one(_OP, [current], _CONFIG, inputs)[1] == 1
        payload = export_autotune_cache()
    assert install_autotune_cache(payload, cache_root=cache_root / "replica") == 0


def test_transfer_validates_before_publication(cache_root, monkeypatch):
    _tune_once(monkeypatch, {0: 3.0, 1: 1.0, 2: 2.0})
    payload = export_autotune_cache()
    replica = cache_root / "replica"
    with pytest.raises(ValueError, match="checksum"):
        install_autotune_cache(payload[:-1], cache_root=replica)
    # A malformed second record must fail before even the first is published.
    bundle = json.loads(payload[hashlib.sha256().digest_size :])
    (entry,) = bundle["entries"]
    bad_key = ("invalid", entry["runner"], (), ([],))
    for fields in (
        {"__tuple__": None},
        {"__dtype__": None},
        autotune_cache_module._encode_key_fields(bad_key),
    ):
        bundle["entries"] = [entry, dict(entry, key=str(bad_key), key_fields=fields)]
        raw = json.dumps(bundle).encode()
        malformed = hashlib.sha256(raw).digest() + raw
        with pytest.raises(ValueError, match="invalid autotune cache entry"):
            install_autotune_cache(malformed, cache_root=replica)
        assert not replica.exists()
    with pytest.raises(ValueError, match="policy mismatch"):
        install_autotune_cache(
            payload,
            cache_root=replica,
            measurement_policy=MeasurementPolicy(cold_l2=True),
        )
    monkeypatch.setattr(
        "flashinfer.autotuner._collect_metadata", lambda: {"gpu": "different GPU"}
    )
    with pytest.raises(ValueError, match="environment"):
        install_autotune_cache(payload, cache_root=replica)
    assert not replica.exists()


class DummyRunnerRejecting(DummyRunner):
    def validate_tactic(self, inputs, tactic):
        return False


def test_invalid_cached_tactic_is_a_loud_miss(cache_root, monkeypatch):
    """Runner-contract revalidation: a stored tactic the runner rejects is a
    cache miss (retune or fallback), never a blind replay (#3566 class)."""
    _tune_once(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})

    _fresh_process()
    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(mode="replay"):
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunnerRejecting()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert tactic == -1  # loud fallback, not the invalid stored tactic
    assert calls == []

    # With tuning enabled the op is re-profiled instead.
    _fresh_process()
    calls = _install_fake_profile(monkeypatch, times={0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2():
        _, tactic = AutoTuner.get().choose_one(
            _OP, [DummyRunnerRejecting()], _CONFIG, [torch.zeros(8, 16)]
        )
    assert len(calls) > 0


def _policy_dependent_profile(monkeypatch):
    """Fake profiler where the eager-measured winner differs from default."""
    calls = []

    def fake_profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        policy = self._effective_measure_policy
        mode = policy.execution_mode if policy is not None else "auto"
        calls.append((mode, tactic))
        times = {-1: 5.0, 0: 1.0, 1: 2.0, 2: 3.0}
        if mode == "eager":
            times = {-1: 5.0, 0: 2.0, 1: 1.0, 2: 3.0}
        return times[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    return calls


def test_bare_serving_after_policy_context_uses_ambient_identity(
    cache_root, monkeypatch
):
    """P1 (codex round 3): after an eager-policy context exits, bare serving
    must serve the ambient (eager) identity's winner — never a winner tuned
    under a different identity that sits in legacy memory."""
    _policy_dependent_profile(monkeypatch)
    inputs = [torch.zeros(8, 16)]
    with autotune_v2():
        _, tactic = AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, inputs)
    assert tactic == 0  # default-identity winner

    with autotune_v2(measurement_policy=MeasurementPolicy(execution_mode="eager")):
        _, tactic = AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, inputs)
    assert tactic == 1  # eager-identity winner

    # Bare call: ambient store is the eager one -> must serve 1, not 0.
    _, tactic = AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, inputs)
    assert tactic == 1


def test_cache_root_switch_repopulates(cache_root, monkeypatch, tmp_path):
    """P1 (codex round 3): switching cache_root must not silently reuse the
    old root's in-memory winners — the new root gets populated."""
    _install_fake_profile(monkeypatch, times={-1: 5.0, 0: 3.0, 1: 1.0, 2: 2.0})
    inputs = [torch.zeros(8, 16)]
    root_b = tmp_path / "root_b"
    with autotune_v2():
        AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, inputs)
    assert len(_entry_files(cache_root)) == 1

    with autotune_v2(cache_root=root_b):
        _, tactic = AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, inputs)
    assert tactic == 1
    assert len(list(root_b.glob("v2/*/entries/*.json"))) == 1  # B populated


class DummyRunnerFlippable(DummyRunner):
    def __init__(self, valid_tactics=(0, 1, 2)):
        super().__init__(valid_tactics)
        self.reject = False

    def validate_tactic(self, inputs, tactic):
        return not self.reject


def test_in_memory_winner_is_revalidated_same_process(cache_root, monkeypatch):
    """P1 (codex round 3): a winner tuned earlier in THIS process is also
    revalidated — a runtime shape the runner now rejects becomes a loud
    fallback, not a blind replay (#3566 without a restart)."""
    _install_fake_profile(monkeypatch, times={-1: 5.0, 0: 3.0, 1: 1.0, 2: 2.0})
    runner = DummyRunnerFlippable()
    inputs = [torch.zeros(8, 16)]
    with autotune_v2():
        _, tactic = AutoTuner.get().choose_one(_OP, [runner], _CONFIG, inputs)
    assert tactic == 1

    runner.reject = True  # e.g. a runtime shape this plan cannot serve
    _, tactic = AutoTuner.get().choose_one(_OP, [runner], _CONFIG, inputs)
    assert tactic == -1  # memory AND disk hits rejected -> clean fallback


def test_invalid_mode_raises(cache_root):
    # common mistake -> clear error
    with (
        pytest.raises(ValueError, match="mode must be 'tune' or 'replay'"),
        autotune_v2(mode="serve"),
    ):
        pass
    # the old boolean no longer works
    with pytest.raises(ValueError), autotune_v2(mode=False):
        pass


def test_sequential_contexts_last_wins_ambient(cache_root, monkeypatch):
    """Sequential (non-nested) contexts each re-attach: the ambient is
    last-wins, so bare serving after them uses the last context's identity."""
    _policy_dependent_profile(monkeypatch)
    inputs = [torch.zeros(8, 16)]
    with autotune_v2():
        AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, inputs)
    with autotune_v2(measurement_policy=MeasurementPolicy(execution_mode="eager")):
        AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, inputs)
    _, tactic = AutoTuner.get().choose_one(_OP, [DummyRunner()], _CONFIG, inputs)
    assert tactic == 1  # eager winner: last top-level attach won the ambient


def test_profiling_inside_capture_fails_fast(cache_root, monkeypatch):
    """codex round-6: starting autotune measurement inside an outer CUDA-graph
    capture must fail fast with a clear message, not a cryptic CUDA error
    (profiling synchronizes / captures its own graph -> nested capture)."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    tuner = AutoTuner.get()
    with pytest.raises(RuntimeError, match="cannot run inside a CUDA graph capture"):
        tuner._profile_single_kernel(DummyRunner(), [torch.zeros(8, 16)], 0, _CONFIG)


@pytest.mark.parametrize("hydrate", ["preload", "lazy", "reload"])
@pytest.mark.parametrize("inherited", [False, True])
def test_effective_profiling_policy_reuse(cache_root, monkeypatch, hydrate, inherited):
    from flashinfer.autotune_cache import autotune_v2_reload

    config = TuningConfig(
        use_cuda_graph=inherited,
        use_cold_l2_cache=inherited,
        cuda_graph_profile_replays=20,
    )
    policy = (
        None
        if inherited
        else MeasurementPolicy(execution_mode="cuda_graph", cold_l2=True)
    )
    runner = DummyRunner()
    inputs = [torch.zeros(8, 16)]
    calls = _install_fake_profile(monkeypatch, {-1: 5.0, 0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(measurement_policy=policy):
        assert AutoTuner.get().choose_one(_OP, [runner], config, inputs)[1] == 1
    (entry_file,) = _entry_files(cache_root)
    entry = json.loads(entry_file.read_text())
    assert entry["profiling_policy"] == [
        "cuda_graph_profile_replays",
        20,
        "l2_cache_policy",
        "cold",
    ]
    if hydrate == "lazy":
        del entry["key_fields"]
        entry_file.write_text(json.dumps(entry))
    tuner = _fresh_process()
    with autotune_v2(mode="replay", measurement_policy=policy):
        pass
    if hydrate == "reload":
        autotune_v2_reload()
    calls.clear()
    with autotune_v2(measurement_policy=policy):
        assert tuner.choose_one(_OP, [runner], config, inputs)[1] == 1
        assert tuner._winner_cache()
        assert list(tuner._profiling_cache_policies.values()) == [
            tuple(entry["profiling_policy"])
        ]
        tuner._managed_decoded.clear()
        assert tuner.choose_one(_OP, [runner], config, inputs)[1] == 1
    assert tuner.choose_one(_OP, [runner], _CONFIG, inputs)[1] == 1
    assert calls == []


@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("changed", ["cold_l2", "replays"])
def test_inherited_policy_change_retunes(cache_root, monkeypatch, fresh, changed):
    original = TuningConfig(
        use_cuda_graph=True, use_cold_l2_cache=True, cuda_graph_profile_replays=20
    )
    updated = TuningConfig(
        use_cuda_graph=True,
        use_cold_l2_cache=changed != "cold_l2",
        cuda_graph_profile_replays=1 if changed == "replays" else 20,
    )
    runner = DummyRunner()
    inputs = [torch.zeros(8, 16)]
    _install_fake_profile(monkeypatch, {-1: 5.0, 0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2():
        AutoTuner.get().choose_one(_OP, [runner], original, inputs)
    if fresh:
        _fresh_process()
    tuner = AutoTuner.get()
    calls = _install_fake_profile(monkeypatch, {-1: 5.0, 0: 3.0, 1: 2.0, 2: 1.0})
    with autotune_v2():
        assert tuner.choose_one(_OP, [runner], updated, inputs)[1] == 2
        assert calls
        calls.clear()
        tuner._winner_cache().clear()
        assert tuner.choose_one(_OP, [runner], updated, inputs)[1] == 2
        assert calls == []
    assert len(_entry_files(cache_root)) == 1
    _fresh_process()
    with autotune_v2():
        assert AutoTuner.get().choose_one(_OP, [runner], updated, inputs)[1] == 2
    assert calls == []


@pytest.mark.parametrize("policy_metadata", [None, "unknown"])
def test_unknown_provenance_replays_then_tunes_once(
    cache_root, monkeypatch, policy_metadata
):
    _tune_once(monkeypatch, {0: 3.0, 1: 1.0, 2: 2.0})
    (entry_file,) = _entry_files(cache_root)
    entry = json.loads(entry_file.read_text())
    del entry["profiling_policy"]
    if policy_metadata is not None:
        entry["profiling_policy"] = policy_metadata
    entry_file.write_text(json.dumps(entry))
    before = entry_file.read_bytes()
    tuner = _fresh_process()
    runner = DummyRunner()
    inputs = [torch.zeros(8, 16)]
    calls = _install_fake_profile(monkeypatch, {-1: 5.0, 0: 3.0, 1: 2.0, 2: 1.0})
    with autotune_v2(mode="replay"):
        assert tuner.choose_one(_OP, [runner], _CONFIG, inputs)[1] == 1
    assert tuner.choose_one(_OP, [runner], _CONFIG, inputs)[1] == 1
    assert calls == [] and entry_file.read_bytes() == before
    with autotune_v2():
        assert tuner.choose_one(_OP, [runner], _CONFIG, inputs)[1] == 2
        assert calls
        calls.clear()
        tuner._winner_cache().clear()
        assert tuner.choose_one(_OP, [runner], _CONFIG, inputs)[1] == 2
    _fresh_process()
    with autotune_v2():
        assert AutoTuner.get().choose_one(_OP, [runner], _CONFIG, inputs)[1] == 2
    assert calls == []


def test_memory_policy_is_partitioned_with_winner(cache_root, monkeypatch):
    tuner = AutoTuner.get()
    runner = DummyRunner()
    inputs = [torch.zeros(8, 16)]
    cold = TuningConfig(
        use_cuda_graph=True, use_cold_l2_cache=True, cuda_graph_profile_replays=20
    )
    hot = TuningConfig(use_cuda_graph=True)
    root_b = cache_root / "b"
    for root, config, winner in [(cache_root, cold, 1), (root_b, hot, 2)]:
        times = {-1: 5.0, 0: 3.0, 1: 2.0, 2: 2.0, winner: 1.0}
        _install_fake_profile(monkeypatch, times)
        with autotune_v2(cache_root=root):
            assert tuner.choose_one(_OP, [runner], config, inputs)[1] == winner
    calls = _install_fake_profile(monkeypatch, {-1: 5.0, 0: 1.0, 1: 2.0, 2: 3.0})
    with autotune_v2(cache_root=cache_root):
        assert tuner.choose_one(_OP, [runner], cold, inputs)[1] == 1
        assert calls == []
        assert tuner.choose_one(_OP, [runner], hot, inputs)[1] == 0
        assert calls
    calls.clear()
    with autotune_v2(cache_root=root_b):
        assert tuner.choose_one(_OP, [runner], hot, inputs)[1] == 2
    assert calls == []


@pytest.mark.parametrize("context", [autotune, autotune_v2])
@pytest.mark.parametrize("unknown_policy", [False, True])
@pytest.mark.parametrize("replays", [1, 20])
def test_direct_lookup_inside_tuning_ignores_managed_policy(
    cache_root, monkeypatch, context, unknown_policy, replays
):
    config = TuningConfig(use_cuda_graph=True)
    runner = DummyRunner()
    inputs = [torch.zeros(8, 16)]
    _install_fake_profile(monkeypatch, {-1: 5.0, 0: 3.0, 1: 1.0, 2: 2.0})
    with autotune_v2(), autotune(cuda_graph_profile_replays=20):
        assert AutoTuner.get().choose_one(_OP, [runner], config, inputs)[1] == 1
    (entry_file,) = _entry_files(cache_root)
    if unknown_policy:
        entry = json.loads(entry_file.read_text())
        del entry["profiling_policy"]
        entry_file.write_text(json.dumps(entry))
    before = entry_file.read_bytes()
    tuner = _fresh_process()
    with autotune_v2(mode="replay"):
        pass
    calls = _install_fake_profile(monkeypatch, {-1: 5.0, 0: 3.0, 1: 2.0, 2: 1.0})
    with context(), autotune(cuda_graph_profile_replays=replays):
        for _ in range(2):
            assert tuner.search_cache(_OP, [runner], ((8, 16),), config, inputs=inputs)[
                :3
            ] == (True, 0, 1)
            assert tuner._winner_cache()
            tuner._managed_decoded.clear()
        assert calls == []
        assert entry_file.read_bytes() == before
        should_profile = unknown_policy or replays != 20
        assert tuner.choose_one(_OP, [runner], config, inputs)[1] == (
            2 if should_profile else 1
        )
        assert bool(calls) == should_profile


def test_retuning_different_runner_returns_new_winner(cache_root, monkeypatch):
    runners = [DummyRunner((0,)), DummyRunnerB((1,))]
    inputs = [torch.zeros(8, 16)]
    config = TuningConfig(use_cuda_graph=True)
    _install_fake_profile(monkeypatch, {-1: 5.0, 0: 1.0, 1: 2.0})
    with autotune_v2():
        assert AutoTuner.get().choose_one(_OP, runners, config, inputs) == (
            runners[0],
            0,
        )
    (old_entry,) = _entry_files(cache_root)
    calls = _install_fake_profile(monkeypatch, {-1: 5.0, 0: 2.0, 1: 1.0})
    with autotune_v2(), autotune(cuda_graph_profile_replays=20):
        assert AutoTuner.get().choose_one(_OP, runners, config, inputs) == (
            runners[1],
            1,
        )
        assert calls
    assert len(_entry_files(cache_root)) == 1
    assert not old_entry.exists()
    assert AutoTuner.get().choose_one(_OP, runners, config, inputs) == (runners[1], 1)
    tuner = _fresh_process()
    with autotune_v2(mode="replay"):
        assert tuner.choose_one(_OP, runners, config, inputs) == (runners[1], 1)


@pytest.mark.parametrize("unknown_policy", [False, True])
def test_pcie_lookup_without_tune_group_reuses_managed_entry(
    cache_root, monkeypatch, unknown_policy
):
    from flashinfer.comm.pcie_ipc_ar import PcieIpcAllReduceWorkspace
    from flashinfer.comm.pcie_ipc_policy import IpcLaunchConfig, IpcVariant
    from flashinfer.comm.pcie_ipc_tuning import (
        PCIE_IPC_CUSTOM_OP,
        pcie_ipc_tuning_config,
    )

    class LookupOnlyRunner(DummyRunner):
        def can_profile(self, device):
            return False

    workspace = PcieIpcAllReduceWorkspace.__new__(PcieIpcAllReduceWorkspace)
    workspace._runner = LookupOnlyRunner()
    workspace._tune_batches = (4,)
    workspace._tune_cache_exists = False
    workspace.world_size = 2
    workspace.max_blocks = 128
    workspace.group = object()
    workspace.device = torch.device("cpu")
    inputs = [torch.empty(4, 4096)]
    config = pcie_ipc_tuning_config((4,))
    tuner = AutoTuner.get()
    key = tuner._get_cache_key(
        PCIE_IPC_CUSTOM_OP, workspace._runner, ((4, 4096),), config
    )
    with autotune_v2(), autotune(cuda_graph_profile_replays=20):
        policy = tuner._profiling_policy(tuner._apply_tuning_overrides(config))
        tuner._active_managed_store.publish(
            key.file_key,
            key.runner_class_name,
            (int(IpcVariant.STAGED), 16, 256),
            key_fields=key.key_fields,
            profiling_policy=None if unknown_policy else policy,
        )
    tuner = _fresh_process()
    calls = _install_fake_profile(monkeypatch, {})
    monkeypatch.setattr(
        "flashinfer.comm.pcie_ipc_ar.dist.all_reduce", lambda *a, **k: None
    )
    seed = IpcLaunchConfig(8, 64, IpcVariant.UNSTAGED)
    with autotune_v2(), autotune(cuda_graph_profile_replays=20):
        for _ in range(2):
            with pytest.warns(RuntimeWarning, match="no matching.*process group"):
                assert workspace._resolve_tuned(inputs[0], seed, tuner) == (
                    IpcLaunchConfig(16, 256, IpcVariant.STAGED)
                )
        assert tuner._winner_cache()
    assert calls == []


@pytest.mark.parametrize("hydrate", ["preload", "lazy", "reload"])
@pytest.mark.parametrize("initial_individual", [False, True])
def test_graph_timing_disk_transition(
    cache_root, monkeypatch, hydrate, initial_individual
):
    from flashinfer.autotune_cache import autotune_v2_reload

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    runner = DummyRunner(valid_tactics=(0, 1))
    inputs = [torch.zeros(1)]
    seen = []

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        mode = tuning_config.use_cuda_graph_individual_timing
        seen.append((mode, tactic))
        return 1.0 if tactic == int(mode) else 2.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    before = TuningConfig(
        use_cuda_graph=True, use_cuda_graph_individual_timing=initial_individual
    )
    after = replace(before, use_cuda_graph_individual_timing=not initial_individual)
    with autotune_v2():
        assert AutoTuner.get().choose_one("review_policy", [runner], before, inputs)[
            1
        ] == int(initial_individual)
    if hydrate == "lazy":
        (entry_file,) = _entry_files(cache_root)
        entry = json.loads(entry_file.read_text())
        del entry["key_fields"]
        entry_file.write_text(json.dumps(entry))
    tuner = _fresh_process()
    with autotune_v2(mode="replay"):
        pass
    if hydrate == "reload":
        autotune_v2_reload()
    seen.clear()
    with autotune_v2():
        assert tuner.choose_one("review_policy", [runner], after, inputs)[1] == int(
            not initial_individual
        )
        assert seen
        seen.clear()
        assert tuner.choose_one("review_policy", [runner], after, inputs)[1] == int(
            not initial_individual
        )
        assert not seen
    tuner = _fresh_process()
    with autotune_v2():
        assert tuner.choose_one("review_policy", [runner], after, inputs)[1] == int(
            not initial_individual
        )
        assert not seen


def test_graph_timing_policy_namespace_and_replay(cache_root, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert MeasurementPolicy().manifest_fields() == {}
    config = TuningConfig(use_cuda_graph=True)
    runner = DummyRunner(valid_tactics=(0, 1))
    inputs = [torch.ones(1)]
    calls = []

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        calls.append(tactic)
        return (
            1.0
            if tactic == int(tuning_config.use_cuda_graph_individual_timing)
            else 2.0
        )

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    policies = [
        MeasurementPolicy(graph_timing=mode) for mode in ("amortized", "individual")
    ]
    for winner, policy in enumerate(policies):
        with autotune_v2(measurement_policy=policy):
            assert (
                AutoTuner.get().choose_one(_OP, [runner], config, inputs)[1] == winner
            )
    assert len(_entry_files(cache_root)) == 2
    calls.clear()
    for winner, policy in enumerate(policies):
        tuner = _fresh_process()
        with autotune_v2(mode="replay", measurement_policy=policy):
            assert tuner.choose_one(_OP, [runner], config, inputs)[1] == winner
        assert tuner.choose_one(_OP, [runner], config, inputs)[1] == winner
    assert not calls


@pytest.mark.parametrize("storage", ["legacy", "managed"])
@pytest.mark.parametrize("objective", ["replays", "individual"])
def test_retuned_runner_survives_serving_and_restart(
    cache_root, monkeypatch, storage, objective
):
    from contextlib import nullcontext

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        "flashinfer.autotuner._collect_metadata",
        lambda: {"gpu": "test GPU", "flashinfer_version": "test"},
    )

    class RunnerA(DummyRunner):
        pass

    class RunnerB(DummyRunner):
        pass

    runners = [RunnerA((0,)), RunnerB((0,))]
    inputs = [torch.ones(1)]
    before = TuningConfig(use_cuda_graph=True)
    after = (
        replace(before, cuda_graph_profile_replays=2)
        if objective == "replays"
        else replace(before, use_cuda_graph_individual_timing=True)
    )

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        want_b = (
            tuning_config.cuda_graph_profile_replays == 2
            if objective == "replays"
            else tuning_config.use_cuda_graph_individual_timing
        )
        return 1.0 if isinstance(runner, RunnerB) == want_b else 2.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    context = autotune_v2 if storage == "managed" else autotune
    paths = [str(cache_root / name) for name in ("first.json", "second.json")]
    tuner = AutoTuner.get()
    with context():
        assert tuner.choose_one(_OP, runners, before, inputs)[0] is runners[0]
        unrelated_tactic = tuner.choose_one("unrelated", [runners[0]], before, inputs)[
            1
        ]
    if storage == "legacy":
        for path in paths:
            tuner.save_configs(path)
        tuner = _fresh_process()
        assert tuner.load_configs(paths[0])
    with context():
        assert tuner.choose_one(_OP, runners, after, inputs)[0] is runners[1]
    assert tuner.choose_one(_OP, runners, after, inputs)[0] is runners[1]
    if storage == "legacy":
        for path in paths:
            tuner.save_configs(path)
    for path in paths if storage == "legacy" else [None]:
        tuner = _fresh_process()
        if path is not None:
            assert tuner.load_configs(path)
        with autotune_v2(mode="replay") if storage == "managed" else nullcontext():
            assert tuner.choose_one(_OP, runners, after, inputs)[0] is runners[1]
            assert (
                tuner.choose_one("unrelated", [runners[0]], before, inputs)[1]
                == unrelated_tactic
            )


@pytest.mark.parametrize("storage", ["legacy", "managed"])
@pytest.mark.parametrize("method", ["choose_one", "rank_tactics"])
@pytest.mark.parametrize("failure", ["all_failed", "prepare_oom"])
def test_failed_single_process_retune_preserves_previous_winner(
    cache_root, monkeypatch, storage, method, failure
):
    from contextlib import nullcontext

    tuner, runner, inputs = AutoTuner.get(), DummyRunner((0, 1)), [torch.ones(1)]
    before = TuningConfig(use_cuda_graph=True)
    after = replace(before, cuda_graph_profile_replays=2)
    context = autotune_v2 if storage == "managed" else autotune
    path = str(cache_root / "legacy.json")
    _install_fake_profile(monkeypatch, {-1: 5.0, 0: 1.0, 1: 2.0})
    with context():
        assert tuner.choose_one(_OP, [runner], before, inputs)[1] == 0
    if storage == "legacy":
        tuner.save_configs(path)
    _install_fake_profile(
        monkeypatch, {-1: float("inf"), 0: float("inf"), 1: float("inf")}
    )
    if failure == "prepare_oom":

        def oom(*args, **kwargs):
            raise MemoryError("simulated preparation failure")

        monkeypatch.setattr(AutoTuner, "_prepare_input_tensors", oom)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    with context():
        if method == "choose_one":
            assert tuner.choose_one(_OP, [runner], after, inputs)[1] == -1
        elif failure == "prepare_oom":
            with pytest.raises(MemoryError):
                tuner.rank_tactics(_OP, [runner], after, inputs, k=2)
        else:
            assert tuner.rank_tactics(_OP, [runner], after, inputs, k=2) == [-1]
    assert tuner.choose_one(_OP, [runner], before, inputs)[1] == 0
    if storage == "legacy":
        tuner.save_configs(path)
    tuner = _fresh_process()
    if storage == "legacy":
        tuner.load_configs(path)
    with autotune_v2(mode="replay") if storage == "managed" else nullcontext():
        assert tuner.choose_one(_OP, [runner], before, inputs)[1] == 0


@pytest.mark.parametrize("method", ["choose_one", "rank_tactics"])
@pytest.mark.parametrize("publish_fails", [False, True])
def test_retune_keeps_entry_visible_until_atomic_replacement(
    cache_root, monkeypatch, method, publish_fails
):
    """A reader between retirement and publication must not memoize a miss."""
    tuner, runner, inputs = AutoTuner.get(), DummyRunner((0, 1)), [torch.ones(1)]
    before = TuningConfig(use_cuda_graph=True)
    after = replace(before, cuda_graph_profile_replays=2)
    _install_fake_profile(monkeypatch, {-1: 5.0, 0: 1.0, 1: 2.0})
    with autotune_v2():
        assert tuner.choose_one(_OP, [runner], before, inputs)[1] == 0

    store = tuner._managed_cache
    key = tuner._get_cache_key(_OP, runner, ((1,),), before).file_key
    reader = ManagedAutotuneCache(store.manifest, store.root)
    observed = []
    atomic_write = autotune_cache_module._atomic_write_json

    def interleaved_write(path, payload):
        if path == store._entry_path(key):
            # Independent reader state, before the writer's atomic replace.
            observed.append(reader.lookup(key))
            if publish_fails:
                raise OSError("simulated publication failure")
        atomic_write(path, payload)

    monkeypatch.setattr(autotune_cache_module, "_atomic_write_json", interleaved_write)
    _install_fake_profile(monkeypatch, {-1: 5.0, 0: 2.0, 1: 1.0})
    with autotune_v2():
        if method == "choose_one":
            assert tuner.choose_one(_OP, [runner], after, inputs)[1] == 1
        else:
            assert tuner.rank_tactics(_OP, [runner], after, inputs, k=2)[0] == 1

    assert len(observed) == 1
    assert observed[0] is not None
    assert observed[0].tactic == 0
    assert reader.lookup(key).tactic == 0
    fresh_reader = ManagedAutotuneCache(store.manifest, store.root)
    assert fresh_reader.lookup(key).tactic == (0 if publish_fails else 1)
    # A failed disk write still leaves the newly measured winner in memory.
    assert tuner.choose_one(_OP, [runner], after, inputs)[1] == 1


@pytest.mark.parametrize("storage", ["legacy", "managed"])
def test_replacement_discards_synthesized_bucket_extras(
    cache_root, monkeypatch, storage
):
    from contextlib import nullcontext
    from flashinfer.autotuner import DynamicTensorSpec

    class ExactShapeRunner(DummyRunner):
        def get_cache_key_extras(self, inputs):
            return (inputs[0].shape[0],)

    runners = [ExactShapeRunner((0,)), DummyRunnerB((1,))]
    before = TuningConfig(
        use_cuda_graph=True,
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(16, 32),
                map_to_tuning_buckets=lambda size: size,
            ),
        ),
    )
    after = replace(before, cuda_graph_profile_replays=2)
    tuner = AutoTuner.get()
    context = autotune_v2 if storage == "managed" else autotune
    _install_fake_profile(monkeypatch, {-1: 5.0, 0: 1.0, 1: 2.0})
    with context():
        tuner.choose_one(_OP, runners, before, [torch.ones(32)])
    path = str(cache_root / "legacy.json")
    if storage == "legacy":
        tuner.save_configs(path)
        tuner = _fresh_process()
        tuner.load_configs(path)
    _install_fake_profile(monkeypatch, {-1: 5.0, 0: 2.0, 1: 1.0})
    # The M=32 bucket must retire extras=(32,), although the call's M is 16.
    with context():
        tuner.choose_one(_OP, runners, after, [torch.ones(16)])
    assert tuner.choose_one(_OP, runners, after, [torch.ones(32)])[0] is runners[1]
    if storage == "legacy":
        tuner.save_configs(path)
    tuner = _fresh_process()
    if storage == "legacy":
        tuner.load_configs(path)
    with autotune_v2(mode="replay") if storage == "managed" else nullcontext():
        assert tuner.choose_one(_OP, runners, after, [torch.ones(32)])[0] is runners[1]


@pytest.mark.parametrize("persistent", [False, True])
def test_shortlist_and_winner_share_measurement_identity(
    cache_root, monkeypatch, persistent
):
    from flashinfer.autotune_cache import autotune_v2_reload

    tuner, runner, inputs = AutoTuner.get(), DummyRunner((0, 1)), [torch.ones(1)]
    calls = []

    def profile(self, runner, inputs, tactic, config, **kwargs):
        calls.append((tactic, config.use_cuda_graph, config.cuda_graph_profile_replays))
        return 1.0 if tactic == int(config.use_cuda_graph) else 2.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    for mode, winner in [("eager", 0), ("cuda_graph", 1), ("eager", 0)]:
        with (
            autotune_v2(
                persistent_cache=persistent,
                measurement_policy=MeasurementPolicy(execution_mode=mode),
            ),
            autotune(cuda_graph_profile_replays=3),
        ):
            count = len(calls)
            assert tuner.rank_tactics(_OP, [runner], _CONFIG, inputs, k=2)[0] == winner
            assert tuner.choose_one(_OP, [runner], _CONFIG, inputs)[1] == winner
            assert len(calls) == (count if count == 4 else count + 2)
    assert not tuner.profiling_cache
    assert not tuner._ranked_tactics_cache
    assert all(replays == 3 for _, _, replays in calls)
    if persistent:
        autotune_v2_reload()
        assert not tuner._ranked_tactics_partitions
        tuner = _fresh_process()
        calls.clear()
        for mode, winner in [("eager", 0), ("cuda_graph", 1)]:
            with autotune_v2(
                mode="replay", measurement_policy=MeasurementPolicy(execution_mode=mode)
            ):
                assert tuner.choose_one(_OP, [runner], _CONFIG, inputs)[1] == winner
        assert calls == []
