"""
Tests for AutoTuner save_configs / load_configs functionality.

These tests exercise the JSON-based config save/load round-trip,
autotune(cache=...) context manager, and the fallback chain in search_cache().

No GPU is required for these tests — they use mock data to populate
the profiling cache and verify serialization behavior.
"""

import contextlib
import json
import logging
import os
import sys
import tempfile
import threading
import types
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import flashinfer.autotuner.autotuner as autotuner_module
from flashinfer.autotuner import (
    AutoTuner,
    TunableRunner,
    TuningConfig,
    _METADATA_KEY,
    _json_to_tactic,
    _tactic_to_json,
    autotune,
)


def _config_entries(data: dict) -> dict:
    """Return only the config entries from a saved JSON dict (strip metadata)."""
    return {k: v for k, v in data.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# Minimal TunableRunner stubs for testing
# ---------------------------------------------------------------------------


class FakeRunnerA(TunableRunner):
    """A minimal TunableRunner for testing."""

    def __init__(self, value=0):
        self.value = value

    def get_valid_tactics(self, inputs, profile):
        return [0, 1, 2]

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        return None


class FakeRunnerB(TunableRunner):
    """A second TunableRunner with a different class name."""

    def __init__(self, value=0):
        self.value = value

    def get_valid_tactics(self, inputs, profile):
        return [0, 1]

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        return None


# ---------------------------------------------------------------------------
# Helper to populate the profiling cache with fake entries
# ---------------------------------------------------------------------------

_TUNING_CONFIG = TuningConfig()


def _populate_cache(tuner, runner, custom_op, profile, tactic, extras=()):
    """Insert a fake entry into the profiling cache."""
    cache_key = AutoTuner._get_cache_key(
        custom_op, runner, profile, _TUNING_CONFIG, extras
    )
    tuner.profiling_cache[cache_key] = (tactic, None)
    tuner._dirty = True


# ---------------------------------------------------------------------------
# Tests: tactic serialization helpers
# ---------------------------------------------------------------------------


class TestTacticConversion:
    @pytest.mark.cpu_only
    def test_int_tactic_roundtrip(self):
        assert _tactic_to_json(5) == 5
        assert _json_to_tactic(5) == 5

    @pytest.mark.cpu_only
    def test_tuple_tactic_to_json(self):
        tactic = (128, (64, 64), (2, 1), True)
        result = _tactic_to_json(tactic)
        assert result == [128, [64, 64], [2, 1], True]

    @pytest.mark.cpu_only
    def test_json_to_tuple_tactic(self):
        json_val = [128, [64, 64], [2, 1], True]
        result = _json_to_tactic(json_val)
        assert result == (128, (64, 64), (2, 1), True)

    @pytest.mark.cpu_only
    def test_nested_roundtrip(self):
        tactic = (256, (128, 128), (1, 2), False)
        assert _json_to_tactic(_tactic_to_json(tactic)) == tactic

    @pytest.mark.cpu_only
    def test_simple_int_list_roundtrip(self):
        """A tactic that is a tuple of ints."""
        tactic = (1, 2, 3)
        json_val = _tactic_to_json(tactic)
        assert json_val == [1, 2, 3]
        assert _json_to_tactic(json_val) == tactic


# ---------------------------------------------------------------------------
# Tests: save_configs / load_configs round-trip
# ---------------------------------------------------------------------------


class TestSaveLoadRoundTrip:
    def setup_method(self):
        """Reset the singleton AutoTuner for each test."""
        AutoTuner._instance = None
        self.tuner = AutoTuner.get()

    def teardown_method(self):
        AutoTuner._instance = None

    @pytest.mark.cpu_only
    def test_save_and_load_basic(self):
        runner = FakeRunnerA(value=42)
        profile = (
            (1, 3584),
            (256, 512, 448),
        )
        _populate_cache(self.tuner, runner, "test::op1", profile, tactic=5)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            self.tuner.save_configs(tmp_path)

            # Read and verify JSON structure (flat dict, no metadata wrapper)
            with open(tmp_path, "r") as f:
                data = json.load(f)

            assert isinstance(data, dict)
            assert _METADATA_KEY in data
            configs = _config_entries(data)
            assert len(configs) == 1

            # Verify config entry uses runner class name, not runner_id
            config_values = list(configs.values())
            runner_name, tactic = config_values[0]
            assert runner_name == "FakeRunnerA"
            assert tactic == 5

            # Load into a fresh tuner and verify
            self.tuner.clear_cache()
            assert len(self.tuner._file_configs) == 0

            self.tuner.load_configs(tmp_path)
            assert len(self.tuner._file_configs) == 1

            # Verify the loaded entry
            loaded_key = list(self.tuner._file_configs.keys())[0]
            loaded_runner_name, loaded_tactic = self.tuner._file_configs[loaded_key]
            assert loaded_runner_name == "FakeRunnerA"
            assert loaded_tactic == 5
        finally:
            os.unlink(tmp_path)

    @pytest.mark.cpu_only
    def test_cold_policy_roundtrip_and_legacy_replacement(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: dict(_FAKE_META)
        )
        runner = FakeRunnerA()
        shapes = ((64, 128),)
        config = TuningConfig(use_cuda_graph=True, use_cold_l2_cache=True)
        key = AutoTuner._get_cache_key("policy_op", runner, shapes, config)
        self.tuner.profiling_cache[key] = (2, None)
        self.tuner._profiling_cache_policies[(None, key)] = (
            self.tuner._profiling_policy(config)
        )
        path = str(tmp_path / "cold.json")
        self.tuner.save_configs(path)

        # A fresh process must reuse the same measurement policy, but retune
        # when either L2 policy or graph replay count changes.
        fresh = AutoTuner()
        assert fresh.load_configs(path)
        fresh.is_tuning_mode = True
        assert fresh.search_cache("policy_op", [runner], shapes, config)[:3] == (
            True,
            0,
            2,
        )
        hot = TuningConfig(use_cuda_graph=True, use_cold_l2_cache=False)
        assert not fresh.search_cache("policy_op", [runner], shapes, hot)[0]
        replay = TuningConfig(
            use_cuda_graph=True, use_cold_l2_cache=True, cuda_graph_profile_replays=2
        )
        assert not fresh.search_cache("policy_op", [runner], shapes, replay)[0]

        # Saving a loaded result must preserve its provenance as well.
        copied = str(tmp_path / "copied.json")
        fresh.save_configs(copied)
        restored = AutoTuner()
        assert restored.load_configs(copied)
        restored.is_tuning_mode = True
        assert restored.search_cache("policy_op", [runner], shapes, config)[0]

        # Legacy replacement must remove the old record's policy. Such entries
        # remain usable for serving, but cannot claim cold-L2 measurements.
        legacy = tmp_path / "legacy.json"
        legacy.write_text(json.dumps({key.file_key: ["FakeRunnerA", 1]}))
        assert restored.load_configs(str(legacy))
        assert not restored.search_cache("policy_op", [runner], shapes, config)[0]
        assert restored.search_cache("policy_op", [runner], shapes, hot)[0]
        restored.is_tuning_mode = False
        assert restored.search_cache("policy_op", [runner], shapes, config)[:3] == (
            True,
            0,
            1,
        )

    @pytest.mark.cpu_only
    def test_save_and_load_tuple_tactic(self):
        """Round-trip with a compound tuple tactic (CuteDSL-style)."""
        runner = FakeRunnerA(value=1)
        profile = ((64, 1024),)
        tactic = (128, (64, 64), (2, 1), True)
        _populate_cache(self.tuner, runner, "cute_dsl::moe", profile, tactic=tactic)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            self.tuner.save_configs(tmp_path)

            self.tuner.clear_cache()
            self.tuner.load_configs(tmp_path)

            loaded_runner_name, loaded_tactic = list(self.tuner._file_configs.values())[
                0
            ]
            assert loaded_runner_name == "FakeRunnerA"
            assert loaded_tactic == tactic
            assert isinstance(loaded_tactic, tuple)
            assert isinstance(loaded_tactic[1], tuple)
        finally:
            os.unlink(tmp_path)

    @pytest.mark.cpu_only
    def test_save_multiple_entries(self):
        runner_a = FakeRunnerA(value=1)
        runner_b = FakeRunnerB(value=2)
        _populate_cache(self.tuner, runner_a, "op1", ((10, 20),), tactic=3)
        _populate_cache(self.tuner, runner_b, "op2", ((30, 40),), tactic=7)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            self.tuner.save_configs(tmp_path)

            with open(tmp_path, "r") as f:
                data = json.load(f)
            assert len(_config_entries(data)) == 2

            self.tuner.clear_cache()
            self.tuner.load_configs(tmp_path)
            assert len(self.tuner._file_configs) == 2
        finally:
            os.unlink(tmp_path)

    @pytest.mark.cpu_only
    def test_save_empty_cache(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            self.tuner.save_configs(tmp_path)

            with open(tmp_path, "r") as f:
                data = json.load(f)
            assert len(_config_entries(data)) == 0
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Tests: load_configs error handling
# ---------------------------------------------------------------------------


class TestLoadConfigsErrors:
    def setup_method(self):
        AutoTuner._instance = None
        self.tuner = AutoTuner.get()

    def teardown_method(self):
        AutoTuner._instance = None

    @pytest.mark.cpu_only
    def test_load_nonexistent_file_raises(self):
        with pytest.raises(FileNotFoundError):
            self.tuner.load_configs("/nonexistent/path/config.json")

    @pytest.mark.cpu_only
    def test_load_invalid_json_raises(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("not valid json {{{")
            tmp_path = f.name

        try:
            with pytest.raises(json.JSONDecodeError):
                self.tuner.load_configs(tmp_path)
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Tests: search_cache fallback chain
# ---------------------------------------------------------------------------


class TestSearchCacheFallbackChain:
    def setup_method(self):
        AutoTuner._instance = None
        self.tuner = AutoTuner.get()

    def teardown_method(self):
        AutoTuner._instance = None

    @pytest.mark.cpu_only
    def test_in_memory_cache_has_priority(self):
        """In-memory cache should be checked before file configs."""
        runner = FakeRunnerA(value=1)
        profile = ((10, 20),)

        # Populate both in-memory cache and file configs
        _populate_cache(self.tuner, runner, "op1", profile, tactic=99)

        cache_key = AutoTuner._get_cache_key("op1", runner, profile, _TUNING_CONFIG)
        file_key = cache_key.file_key
        self.tuner._file_configs[file_key] = ("FakeRunnerA", 55)

        is_hit, runner_id, tactic, _ = self.tuner.search_cache(
            "op1", [runner], profile, _TUNING_CONFIG
        )
        assert is_hit
        assert tactic == 99  # in-memory, not file's 55

    @pytest.mark.cpu_only
    def test_file_configs_used_on_memory_miss(self):
        """File configs should be used when in-memory cache misses."""
        runner = FakeRunnerA(value=1)
        profile = ((10, 20),)

        cache_key = AutoTuner._get_cache_key("op1", runner, profile, _TUNING_CONFIG)
        file_key = cache_key.file_key
        self.tuner._file_configs[file_key] = ("FakeRunnerA", 42)

        is_hit, runner_id, tactic, _ = self.tuner.search_cache(
            "op1", [runner], profile, _TUNING_CONFIG
        )
        assert is_hit
        assert tactic == 42
        assert runner_id == 0

    @pytest.mark.cpu_only
    def test_runner_name_resolution(self):
        """File config runner name should resolve to correct index in runners list."""
        runner_a = FakeRunnerA(value=1)
        runner_b = FakeRunnerB(value=2)
        profile = ((10, 20),)

        # File config says FakeRunnerB won
        cache_key = AutoTuner._get_cache_key("op1", runner_b, profile, _TUNING_CONFIG)
        file_key = cache_key.file_key
        self.tuner._file_configs[file_key] = ("FakeRunnerB", 11)

        # Pass runners in order [A, B] — B is at index 1
        is_hit, runner_id, tactic, _ = self.tuner.search_cache(
            "op1", [runner_a, runner_b], profile, _TUNING_CONFIG
        )
        assert is_hit
        assert runner_id == 1  # FakeRunnerB is at index 1
        assert tactic == 11

    @pytest.mark.cpu_only
    def test_fallback_when_nothing_cached(self):
        """Should return fallback when no source has a match."""
        runner = FakeRunnerA(value=1)
        is_hit, runner_id, tactic, _ = self.tuner.search_cache(
            "op_not_cached", [runner], ((999, 999),), _TUNING_CONFIG
        )
        assert not is_hit
        assert runner_id == 0
        assert tactic == -1

    @pytest.mark.cpu_only
    def test_clear_cache_resets_all(self):
        """clear_cache should reset in-memory cache and file configs."""
        runner = FakeRunnerA(value=1)
        _populate_cache(self.tuner, runner, "op1", ((1, 2),), tactic=5)
        self.tuner._file_configs["some_key"] = ("FakeRunnerA", 3)

        self.tuner.clear_cache()

        assert len(self.tuner.profiling_cache) == 0
        assert len(self.tuner._file_configs) == 0


# ---------------------------------------------------------------------------
# Tests: end-to-end save -> load -> search_cache
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def setup_method(self):
        AutoTuner._instance = None
        self.tuner = AutoTuner.get()

    def teardown_method(self):
        AutoTuner._instance = None

    @pytest.mark.cpu_only
    def test_save_then_load_then_search(self):
        """Full workflow: tune -> save -> clear -> load -> search hits."""
        runner = FakeRunnerA(value=10)
        profile = ((32, 7168),)
        _populate_cache(self.tuner, runner, "my_op", profile, tactic=3)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            # Save
            self.tuner.save_configs(tmp_path)

            # Clear everything
            self.tuner.clear_cache()
            assert len(self.tuner.profiling_cache) == 0
            assert len(self.tuner._file_configs) == 0

            # Load
            self.tuner.load_configs(tmp_path)

            # Search should hit
            is_hit, runner_id, tactic, _ = self.tuner.search_cache(
                "my_op", [runner], profile, _TUNING_CONFIG
            )
            assert is_hit
            assert runner_id == 0
            assert tactic == 3
        finally:
            os.unlink(tmp_path)

    @pytest.mark.cpu_only
    def test_save_merges_loaded_and_profiled_configs(self):
        """save_configs should include both loaded file configs and in-memory profiled configs."""
        runner_b = FakeRunnerB(value=2)

        # Simulate loaded file configs
        self.tuner._file_configs["('old_op', 'FakeRunnerA', ((1, 2),), ())"] = (
            "FakeRunnerA",
            10,
        )

        # Add new in-memory profiled result
        _populate_cache(self.tuner, runner_b, "new_op", ((3, 4),), tactic=20)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            self.tuner.save_configs(tmp_path)

            with open(tmp_path, "r") as f:
                data = json.load(f)

            # Should contain both entries
            assert len(_config_entries(data)) == 2

            # Verify old loaded config is included
            assert "('old_op', 'FakeRunnerA', ((1, 2),), ())" in data
            old_entry = data["('old_op', 'FakeRunnerA', ((1, 2),), ())"]
            assert old_entry == ["FakeRunnerA", 10]
        finally:
            os.unlink(tmp_path)

    @pytest.mark.cpu_only
    def test_save_profiled_overrides_loaded_for_same_key(self):
        """In-memory profiled results should override loaded file configs for the same key."""
        runner = FakeRunnerA(value=1)
        profile = ((10, 20),)

        # Simulate a loaded config for this key
        cache_key = AutoTuner._get_cache_key("op1", runner, profile, _TUNING_CONFIG)
        file_key = cache_key.file_key
        self.tuner._file_configs[file_key] = ("FakeRunnerA", 99)

        # Add a newer in-memory result for the same op/runner/profile
        _populate_cache(self.tuner, runner, "op1", profile, tactic=42)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            self.tuner.save_configs(tmp_path)

            with open(tmp_path, "r") as f:
                data = json.load(f)

            # Only one entry (merged), with the in-memory value
            configs = _config_entries(data)
            assert len(configs) == 1
            entry = list(configs.values())[0]
            assert entry[1] == 42  # in-memory wins over loaded 99
        finally:
            os.unlink(tmp_path)


class CudnnFakeRunner(FakeRunnerA):
    """A runner whose integer tactics load_configs skips as legacy cuDNN ones."""


class TestSaveKeepsAnotherWritersEntry:
    """Another process may save a key to the same file after this process
    loaded it from there. This process's later save keeps that entry."""

    PROFILE = ((10, 20),)

    def teardown_method(self):
        AutoTuner._instance = None

    @staticmethod
    def _process():
        AutoTuner._instance = None
        return AutoTuner.get()

    def _key(self, op, runner=None):
        return AutoTuner._get_cache_key(
            op, runner or FakeRunnerA(), self.PROFILE, _TUNING_CONFIG
        ).file_key

    def _save(self, tuner, path, op=None, tactic=None, runner=None):
        if op is not None:
            _populate_cache(tuner, runner or FakeRunnerA(), op, self.PROFILE, tactic)
        tuner.save_configs(path)

    @staticmethod
    def _saved(path):
        with open(path) as f:
            return {k: v[1] for k, v in _config_entries(json.load(f)).items()}

    @pytest.mark.cpu_only
    def test_loaded_entry_does_not_replace_a_newer_one(self, tmp_path):
        path = str(tmp_path / "cache.json")
        self._save(self._process(), path, "op1", 1)
        loader = self._process()
        assert loader.load_configs(path)
        self._save(self._process(), path, "op1", 2)
        self._save(loader, path, "op2", 5)
        assert self._saved(path) == {self._key("op1"): 2, self._key("op2"): 5}

    @pytest.mark.cpu_only
    def test_loaded_entry_fills_a_missing_key(self, tmp_path):
        path = str(tmp_path / "cache.json")
        self._save(self._process(), path, "op1", 1)
        loader = self._process()
        assert loader.load_configs(path)
        os.unlink(path)
        self._save(loader, path, "op2", 5)
        assert self._saved(path) == {self._key("op1"): 1, self._key("op2"): 5}

    @pytest.mark.cpu_only
    def test_loaded_entry_replaces_an_entry_it_did_not_load(self, tmp_path):
        """Saved to another file, a loaded entry replaces that file's entry."""
        path, other = str(tmp_path / "cache.json"), str(tmp_path / "other.json")
        self._save(self._process(), path, "op1", 1)
        self._save(self._process(), other, "op1", 5)
        loader = self._process()
        assert loader.load_configs(path)
        self._save(loader, other)
        assert self._saved(other) == {self._key("op1"): 1}

    @pytest.mark.cpu_only
    def test_loaded_entry_replaces_a_listed_entry(self, tmp_path, monkeypatch):
        """An entry this process's tactics blocklist lists is not kept over
        the entry this process loaded, also when it loaded that entry from
        another file after dropping the listed one."""
        path, other = str(tmp_path / "cache.json"), str(tmp_path / "other.json")
        self._save(self._process(), path, "op1", 1)
        self._save(self._process(), other, "op1", 2)
        listing = tmp_path / "blocklist.json"
        listing.write_text(json.dumps({"invalid_tactics": {"op1::FakeRunnerA": [1]}}))
        monkeypatch.setenv("FLASHINFER_TACTICS_BLOCKLIST", str(listing))
        loader = self._process()
        assert loader.load_configs(path)  # drops op1 = 1
        assert loader.load_configs(other)  # loads op1 = 2
        self._save(loader, path, "op2", 5)
        assert self._saved(path) == {self._key("op1"): 2, self._key("op2"): 5}

    @pytest.mark.cpu_only
    def test_loaded_entry_replaces_a_legacy_cudnn_entry(self, tmp_path):
        """load_configs skips a legacy cuDNN integer tactic, so the entry this
        process loaded for the key replaces it."""
        path, other = str(tmp_path / "cache.json"), str(tmp_path / "other.json")
        runner = CudnnFakeRunner()
        self._save(self._process(), path, "op1", 7, runner)
        self._save(self._process(), other, "op1", (0, 2), runner)
        loader = self._process()
        loader.load_configs(path)  # skips op1 = 7
        assert loader.load_configs(other)  # loads op1 = (0, 2)
        self._save(loader, path, "op2", 5)
        assert self._saved(path) == {
            self._key("op1", runner): [0, 2],
            self._key("op2"): 5,
        }

    @pytest.mark.cpu_only
    def test_saved_tuned_winner_does_not_replace_a_newer_one(self, tmp_path):
        path = str(tmp_path / "cache.json")
        writer = self._process()
        self._save(writer, path, "op1", 1)
        other = self._process()
        assert other.load_configs(path)
        self._save(other, path, "op1", 2)
        self._save(writer, path, "op2", 5)
        assert self._saved(path) == {self._key("op1"): 2, self._key("op2"): 5}

    @pytest.mark.cpu_only
    def test_saved_tuned_winner_across_two_autotune_contexts(
        self, tmp_path, monkeypatch
    ):
        path = str(tmp_path / "cache.json")
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        writer = self._process()
        with autotune(True, cache=path):
            _populate_cache(writer, FakeRunnerA(), "op1", self.PROFILE, 1)
        other = self._process()
        assert other.load_configs(path)
        self._save(other, path, "op1", 2)
        AutoTuner._instance = writer
        with autotune(True, cache=path):
            _populate_cache(writer, FakeRunnerA(), "op2", self.PROFILE, 5)
        assert self._saved(path) == {self._key("op1"): 2, self._key("op2"): 5}

    @pytest.mark.cpu_only
    def test_saved_tuned_winner_now_blocklisted_is_not_rewritten(self, tmp_path):
        path = str(tmp_path / "cache.json")
        writer = self._process()
        self._save(writer, path, "op1", 1)
        listing = tmp_path / "blocklist.json"
        listing.write_text(json.dumps({"invalid_tactics": {"op1::FakeRunnerA": [1]}}))
        writer._blocklist.load(str(listing))
        assert writer.load_configs(path)  # drops op1 = 1 as blocklisted
        self._save(writer, path, "op2", 5)
        assert self._saved(path) == {self._key("op2"): 5}

    @pytest.mark.cpu_only
    def test_clean_process_does_not_revert_namespaced_records(self, tmp_path):
        path = str(tmp_path / "cache.json")
        writer_a = self._process()
        writer_a.publish_namespaced_records("ns", {"k": 1})
        writer_a.save_configs(path)

        reader = self._process()
        assert reader.load_configs(path)

        writer_b = self._process()
        assert writer_b.load_configs(path)
        writer_b.publish_namespaced_records("ns", {"k": 2})
        writer_b.save_configs(path)

        self._save(reader, path, "op1", 1)
        with open(path) as f:
            data = json.load(f)
        assert data[autotuner_module._NAMESPACED_RECORDS_KEY]["ns"] == {"k": 2}
        assert {k: v[1] for k, v in _config_entries(data).items()} == {
            self._key("op1"): 1
        }

    @pytest.mark.cpu_only
    def test_reload_does_not_revive_retired_or_rejected_entry(self, tmp_path):
        path = str(tmp_path / "cache.json")
        runner = FakeRunnerA()
        inputs = [torch.zeros(10, 20)]
        self._save(self._process(), path, "op1", 1, runner)

        tuner = self._process()
        assert tuner.load_configs(path)
        tuner._discard_profile_cache(
            "op1",
            [runner],
            self.PROFILE,
            _TUNING_CONFIG,
            inputs,
            record_group_rejection=True,
        )
        assert tuner.load_configs(path)
        hit, _, _, _ = tuner.search_cache(
            "op1", [runner], self.PROFILE, _TUNING_CONFIG, inputs=inputs
        )
        assert not hit
        tuner.save_configs(path)
        assert self._saved(path) == {}

    @pytest.mark.cpu_only
    def test_v1_lookup_skips_group_rejected_entry(self):
        runner = FakeRunnerA()
        inputs = [torch.zeros(10, 20)]
        tuner = self._process()
        key = self._key("op1", runner)
        tuner._file_configs[key] = ("FakeRunnerA", 1)
        tuner._rejected_file_keys.setdefault(None, set()).add(key)
        hit, _, _, _ = tuner.search_cache(
            "op1", [runner], self.PROFILE, _TUNING_CONFIG, inputs=inputs
        )
        assert not hit

    @pytest.mark.cpu_only
    def test_retuned_winner_overwrites_disk_and_clears_invalidation(self, tmp_path):
        path = str(tmp_path / "cache.json")
        runner = FakeRunnerA()
        inputs = [torch.zeros(10, 20)]
        writer = self._process()
        self._save(writer, path, "op1", 1, runner)
        other = self._process()
        assert other.load_configs(path)
        self._save(other, path, "op1", 2, runner)
        # Re-tuning op1 freshly (even to the same tactic 1) overwrites disk.
        self._save(writer, path, "op1", 1, runner)
        assert self._saved(path) == {self._key("op1", runner): 1}

        # Retiring then re-tuning via _cache_profile_result allows future reloads.
        writer._discard_profile_cache(
            "op1", [runner], self.PROFILE, _TUNING_CONFIG, inputs
        )
        cache_key = AutoTuner._get_cache_key(
            "op1", runner, self.PROFILE, _TUNING_CONFIG
        )
        writer._cache_profile_result(cache_key, None, _TUNING_CONFIG, 2, {})
        writer.save_configs(path)
        writer.profiling_cache.clear()
        assert writer.load_configs(path)
        hit, _, tactic, _ = writer.search_cache(
            "op1", [runner], self.PROFILE, _TUNING_CONFIG, inputs=inputs
        )
        assert hit and tactic == 2

    @pytest.mark.cpu_only
    def test_saved_tuned_winner_with_policy_preserves_newer_entry(self, tmp_path):
        path = str(tmp_path / "cache.json")
        runner = FakeRunnerA()
        writer = self._process()
        key = AutoTuner._get_cache_key("op1", runner, self.PROFILE, _TUNING_CONFIG)
        writer._cache_profile_result(key, None, _TUNING_CONFIG, 1, {"time_ms": 1.0})
        writer.save_configs(path)

        other = self._process()
        assert other.load_configs(path)
        other_key = AutoTuner._get_cache_key(
            "op1", runner, self.PROFILE, _TUNING_CONFIG
        )
        other._cache_profile_result(
            other_key, None, _TUNING_CONFIG, 2, {"time_ms": 0.5}
        )
        other.save_configs(path)

        self._save(writer, path, "op2", 5, runner)
        assert self._saved(path) == {
            self._key("op1", runner): 2,
            self._key("op2", runner): 5,
        }

    @pytest.mark.cpu_only
    def test_repeated_save_keeps_profiling_alias_precedence(self, tmp_path):
        """Two runtime keys that share a file_key (different runner_hash) pick
        the same winner on every save: the later alias, as on the first save."""
        path = str(tmp_path / "cache.json")
        tuner = self._process()
        first, second = FakeRunnerA(value=1), FakeRunnerA(value=2)
        assert hash(first) != hash(second)
        _populate_cache(tuner, first, "op1", self.PROFILE, 1)
        _populate_cache(tuner, second, "op1", self.PROFILE, 2)
        assert self._key("op1", first) == self._key("op1", second)
        for _ in range(3):
            tuner.save_configs(path)
            assert self._saved(path) == {self._key("op1", first): 2}

    @pytest.mark.cpu_only
    def test_second_save_keeps_a_retuned_loaded_entry(self, tmp_path):
        path = str(tmp_path / "cache.json")
        self._save(self._process(), path, "op1", 1)
        tuner = self._process()
        assert tuner.load_configs(path)
        self._save(tuner, path, "op1", 2)  # re-tune the loaded key, then save
        self._save(tuner, path, "op2", 5)  # a later save; no other writer
        assert self._saved(path) == {self._key("op1"): 2, self._key("op2"): 5}

    @pytest.mark.cpu_only
    def test_retuned_loaded_entry_reaches_the_file_it_came_from(self, tmp_path):
        path, other = str(tmp_path / "cache.json"), str(tmp_path / "other.json")
        self._save(self._process(), path, "op1", 1)
        tuner = self._process()
        assert tuner.load_configs(path)
        self._save(tuner, other, "op1", 2)  # export to another file first
        self._save(tuner, path)
        assert self._saved(path) == {self._key("op1"): 2}

    @pytest.mark.cpu_only
    def test_retuned_winner_is_unsaved_for_each_destination(self, tmp_path):
        """Saving a re-tuned winner to one file does not mark it as saved to
        the file it was loaded from, even if another writer changed it there."""
        path, other = str(tmp_path / "cache.json"), str(tmp_path / "other.json")
        self._save(self._process(), path, "op1", 1)
        tuner = self._process()
        assert tuner.load_configs(path)
        self._save(tuner, other, "op1", 2)  # export the re-tuned winner first
        writer = self._process()
        assert writer.load_configs(path)
        self._save(writer, path, "op1", 3)  # another writer changes op1 here
        AutoTuner._instance = tuner
        self._save(tuner, path)
        assert self._saved(path) == {self._key("op1"): 2}
        assert self._saved(other) == {self._key("op1"): 2}

    @pytest.mark.cpu_only
    def test_saved_winner_beats_entry_loaded_from_another_file(self, tmp_path):
        """A winner already saved here is not replaced by an entry that was
        loaded from a different file, when nothing changed this file."""
        path, other = str(tmp_path / "cache.json"), str(tmp_path / "other.json")
        self._save(self._process(), other, "op1", 5)
        tuner = self._process()
        self._save(tuner, path, "op1", 1)
        assert tuner.load_configs(other)  # loads op1 = 5
        self._save(tuner, path)
        assert self._saved(path) == {self._key("op1"): 1}

    @pytest.mark.cpu_only
    def test_blocked_winner_stays_unsaved_until_it_is_allowed(self, tmp_path):
        """A tuned winner the save skipped as blocklisted was not written, so
        a later save writes it once the blocklist permits it."""
        path = str(tmp_path / "cache.json")
        self._save(self._process(), path, "op1", 1)
        tuner = self._process()
        assert tuner.load_configs(path)
        _populate_cache(tuner, FakeRunnerA(), "op1", self.PROFILE, 2)  # re-tune
        assert tuner.load_configs(path)  # reload the old file: op1 = 1
        listing = tmp_path / "blocklist.json"
        listing.write_text(json.dumps({"invalid_tactics": {"op1::FakeRunnerA": [2]}}))
        tuner._blocklist.load(str(listing))
        tuner.save_configs(path)  # skips the blocked winner
        assert self._saved(path) == {self._key("op1"): 1}
        listing.write_text(json.dumps({"invalid_tactics": {"op1::FakeRunnerA": [99]}}))
        tuner._blocklist.load(str(listing))
        tuner.save_configs(path)
        assert self._saved(path) == {self._key("op1"): 2}

    @pytest.mark.cpu_only
    def test_loaded_namespace_reaches_another_existing_file(self, tmp_path):
        """A namespace this process loaded but did not change fills a
        different existing file that lacks it; the same file keeps another
        writer's update."""
        path, other = str(tmp_path / "cache.json"), str(tmp_path / "other.json")
        key = autotuner_module._NAMESPACED_RECORDS_KEY
        writer = self._process()
        writer.publish_namespaced_records("ns", {"k": 1})
        writer.save_configs(path)
        self._save(self._process(), other, "op1", 5)  # existing, no "ns"
        loader = self._process()
        assert loader.load_configs(path)
        loader.save_configs(other)
        with open(other) as f:
            assert json.load(f)[key]["ns"] == {"k": 1}

    @pytest.mark.cpu_only
    def test_loaded_entry_does_not_revive_removed_key(self, tmp_path):
        """A key removed from the same existing cache file by another writer is
        not brought back by a stale loaded entry or already-saved winner."""
        path = str(tmp_path / "cache.json")
        runner = FakeRunnerA()
        inputs = [torch.zeros(10, 20)]
        writer = self._process()
        self._save(writer, path, "op1", 1, runner)

        loader = self._process()
        assert loader.load_configs(path)

        other = self._process()
        assert other.load_configs(path)
        other._discard_profile_cache(
            "op1",
            [runner],
            self.PROFILE,
            _TUNING_CONFIG,
            inputs,
            record_group_rejection=True,
        )
        other.save_configs(path)
        assert self._saved(path) == {}

        self._save(loader, path, "op2", 5, runner)
        assert self._saved(path) == {self._key("op2", runner): 5}

        self._save(writer, path, "op3", 7, runner)
        assert self._saved(path) == {
            self._key("op2", runner): 5,
            self._key("op3", runner): 7,
        }

    @pytest.mark.cpu_only
    def test_autotune_v2_reload_preserves_retuned_winner_and_pending_retirements(
        self, tmp_path
    ):
        """autotune_v2_reload() keeps a re-tuned winner on disk (discarded from
        _invalidated_file_keys by _cache_profile_result) without reviving an
        unsaved retirement of a superseded runner."""
        from flashinfer.autotune_cache import autotune_v2_reload

        path = str(tmp_path / "cache.json")
        runner_a = FakeRunnerA()
        runner_b = FakeRunnerB()
        inputs = [torch.zeros(10, 20)]
        writer = self._process()
        self._save(writer, path, "op1", 1, runner_a)
        assert writer.load_configs(path)

        key_a = AutoTuner._get_cache_key("op1", runner_a, self.PROFILE, _TUNING_CONFIG)
        writer._discard_profile_cache(
            "op1",
            [runner_a],
            self.PROFILE,
            _TUNING_CONFIG,
            inputs,
            republish_key=key_a.file_key,
        )
        writer._cache_profile_result(key_a, None, _TUNING_CONFIG, 2, {})
        writer.save_configs(path)
        assert self._saved(path) == {self._key("op1", runner_a): 2}

        autotune_v2_reload()
        self._save(writer, path, "op2", 5, runner_a)
        assert self._saved(path) == {
            self._key("op1", runner_a): 2,
            self._key("op2", runner_a): 5,
        }

        # An unsaved retirement (runner_b beats runner_a) must survive reload
        # so the next save still removes runner_a's stale entry from disk.
        key_b = AutoTuner._get_cache_key("op1", runner_b, self.PROFILE, _TUNING_CONFIG)
        writer._discard_profile_cache(
            "op1",
            [runner_a, runner_b],
            self.PROFILE,
            _TUNING_CONFIG,
            inputs,
            republish_key=key_b.file_key,
        )
        writer._cache_profile_result(key_b, None, _TUNING_CONFIG, 3, {})
        autotune_v2_reload()
        writer.save_configs(path)
        assert self._saved(path) == {self._key("op2", runner_a): 5}

    @pytest.mark.cpu_only
    def test_retirement_covers_legacy_alias_entry(self, tmp_path, monkeypatch):
        """Retiring a key also removes its legacy-alias entry from v1 cache
        files and v2 managed stores so a restart does not serve it again."""
        from flashinfer.autotune_cache import autotune_v2

        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )

        class LegacyAliasRunner(FakeRunnerA):
            def get_cache_key_extras(self, inputs):
                return ("arch",)

            def legacy_cache_key_extras(self, inputs):
                return ((),)

            def validate_cached_tactic(self, inputs, tactic):
                return True

        runner = LegacyAliasRunner()
        inputs = [torch.zeros(10, 20)]
        legacy_key = AutoTuner._get_cache_key(
            "op1", runner, self.PROFILE, _TUNING_CONFIG, ()
        )
        current_key = AutoTuner._get_cache_key(
            "op1", runner, self.PROFILE, _TUNING_CONFIG, ("arch",)
        )
        assert legacy_key.file_key != current_key.file_key

        # v1 cache file
        path = str(tmp_path / "cache.json")
        with open(path, "w") as f:
            json.dump(
                {
                    autotuner_module._METADATA_KEY: {"gpu": "test-gpu"},
                    legacy_key.file_key: ["LegacyAliasRunner", 1],
                },
                f,
            )

        tuner = self._process()
        assert tuner.load_configs(path)
        tuner._discard_profile_cache(
            "op1",
            [runner],
            self.PROFILE,
            _TUNING_CONFIG,
            inputs,
            record_group_rejection=True,
        )
        tuner.save_configs(path)
        assert self._saved(path) == {}

        restarted = self._process()
        assert restarted.load_configs(path)
        hit, _, _, _ = restarted.search_cache(
            "op1", [runner], self.PROFILE, _TUNING_CONFIG, inputs=inputs
        )
        assert not hit

        # v2 managed store
        root = tmp_path / "v2_cache"

        def replay_after_restart():
            restarted = self._process()
            with autotune_v2(mode="replay", cache_root=root):
                hit, _, tactic, _ = restarted.search_cache(
                    "op1", [runner], self.PROFILE, _TUNING_CONFIG, inputs=inputs
                )
            return hit, tactic

        tuner = self._process()
        with autotune_v2(mode="tune", cache_root=root):
            store = tuner._active_managed_store
            assert store is not None
            store.publish(
                legacy_key.file_key,
                "LegacyAliasRunner",
                1,
                key_fields=legacy_key.key_fields,
            )
        # The stored entry is served until it is retired.
        assert replay_after_restart() == (True, 1)

        tuner = self._process()
        with autotune_v2(mode="tune", cache_root=root):
            tuner._discard_profile_cache(
                "op1",
                [runner],
                self.PROFILE,
                _TUNING_CONFIG,
                inputs,
                record_group_rejection=True,
            )
        hit, _ = replay_after_restart()
        assert not hit

    @pytest.mark.cpu_only
    def test_retune_keeps_shared_legacy_alias_entry(self, tmp_path, monkeypatch):
        """Tuning one configuration keeps the legacy entry that another one
        still replays. Its own new entry takes precedence after a restart."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )

        class PdlRunner(FakeRunnerA):
            def get_cache_key_extras(self, inputs):
                return ("base", self.value)

            def legacy_cache_key_extras(self, inputs):
                return (("base",),)

            def validate_cached_tactic(self, inputs, tactic):
                return True

        pdl_on, pdl_off = PdlRunner(value=True), PdlRunner(value=False)
        inputs = [torch.zeros(10, 20)]
        key = AutoTuner._get_cache_key(
            "op1", pdl_on, self.PROFILE, _TUNING_CONFIG, ("base", True)
        )
        legacy_key = AutoTuner._get_cache_key(
            "op1", pdl_on, self.PROFILE, _TUNING_CONFIG, ("base",)
        )
        path = str(tmp_path / "cache.json")
        with open(path, "w") as f:
            json.dump(
                {
                    autotuner_module._METADATA_KEY: {"gpu": "test-gpu"},
                    legacy_key.file_key: ["PdlRunner", 1],
                },
                f,
            )

        tuner = self._process()
        with autotune(True, cache=path):
            tuner._discard_profile_cache(
                "op1",
                [pdl_on],
                self.PROFILE,
                _TUNING_CONFIG,
                inputs,
                republish_key=key.file_key,
            )
            tuner._cache_profile_result(key, None, _TUNING_CONFIG, 2, {})

        restarted = self._process()
        assert restarted.load_configs(path)
        for runner, expected in ((pdl_on, 2), (pdl_off, 1)):
            hit, _, tactic, _ = restarted.search_cache(
                "op1", [runner], self.PROFILE, _TUNING_CONFIG, inputs=inputs
            )
            assert (hit, tactic) == (True, expected)

    @pytest.mark.cpu_only
    def test_retune_retires_other_runner_instance_same_file_key(self):
        """A retune under another measurement policy retires other runner_hash
        instances sharing the same file_key, so they stop serving the
        superseded tactic."""
        first, second = FakeRunnerA(value=1), FakeRunnerA(value=2)
        assert hash(first) != hash(second)
        inputs = [torch.zeros(10, 20)]
        retuned = TuningConfig(use_cuda_graph=True, cuda_graph_profile_replays=4)
        tuner = self._process()
        _populate_cache(tuner, first, "op1", self.PROFILE, 1)

        key_second = AutoTuner._get_cache_key("op1", second, self.PROFILE, retuned)
        assert key_second.file_key == self._key("op1", first)
        tuner._discard_profile_cache(
            "op1",
            [second],
            self.PROFILE,
            retuned,
            inputs,
            republish_key=key_second.file_key,
        )
        tuner._cache_profile_result(key_second, None, retuned, 2, {})

        hit, _, tactic, _ = tuner.search_cache(
            "op1", [first], self.PROFILE, _TUNING_CONFIG, inputs=inputs
        )
        assert not (hit and tactic == 1)

    @pytest.mark.cpu_only
    def test_live_runner_instances_do_not_evict_each_other(self, monkeypatch):
        """Two live instances that share a file_key, such as MoE layers with
        different expert offsets, are each profiled once and both replay."""
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
        profiled = []

        def profile(self, runner, inputs, tactic, config, **kwargs):
            profiled.append(runner.value)
            return 1.0 if tactic == 1 else 2.0

        monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
        first, second = FakeRunnerA(value=0), FakeRunnerA(value=32)
        assert hash(first) != hash(second)
        assert self._key("op1", first) == self._key("op1", second)
        inputs = [torch.zeros(10, 20)]
        tuner = self._process()

        with autotune(True):
            for runner in (first, second, first, second):
                tuner.choose_one("op1", [runner], _TUNING_CONFIG, inputs)
        num_tactics = len(first.get_valid_tactics(inputs, None))
        assert profiled == [0] * num_tactics + [32] * num_tactics
        for runner in (first, second):
            _, tactic = tuner.choose_one("op1", [runner], _TUNING_CONFIG, inputs)
            assert tactic == 1

    @pytest.mark.cpu_only
    def test_nested_autotune_contexts_save_outer_cache(self, tmp_path, monkeypatch):
        """An inner autotune(True, cache=f2) exit clears _dirty, but the outer
        autotune(True, cache=f1) context must still save f1 on exit."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        f1 = str(tmp_path / "f1.json")
        f2 = str(tmp_path / "f2.json")

        tuner = self._process()
        with autotune(True, cache=f1):
            _populate_cache(tuner, FakeRunnerA(), "op1", self.PROFILE, 1)
            with autotune(True, cache=f2):
                _populate_cache(tuner, FakeRunnerA(), "op2", self.PROFILE, 2)
        assert self._saved(f2) == {self._key("op1"): 1, self._key("op2"): 2}
        assert self._saved(f1) == {self._key("op1"): 1, self._key("op2"): 2}

        # clear_cache inside a cache context still suppresses an empty save.
        f3 = str(tmp_path / "f3.json")
        tuner = self._process()
        with autotune(True, cache=f3):
            _populate_cache(tuner, FakeRunnerA(), "op1", self.PROFILE, 1)
            tuner.clear_cache()
        assert not os.path.exists(f3)

        # Nested contexts keep namespaced records isolated per cache path.
        f4 = str(tmp_path / "f4.json")
        f5 = str(tmp_path / "f5.json")
        tuner = self._process()
        with autotune(True, cache=f4):
            tuner.publish_namespaced_records("outer_ns", {"k": "outer"})
            with autotune(True, cache=f5):
                tuner.publish_namespaced_records("inner_ns", {"k": "inner"})
        ns_key = autotuner_module._NAMESPACED_RECORDS_KEY
        with open(f5) as f:
            assert json.load(f)[ns_key] == {"inner_ns": {"k": "inner"}}
        with open(f4) as f:
            assert json.load(f)[ns_key] == {"outer_ns": {"k": "outer"}}

        # Inner namespace-only publish does not create an empty outer cache file.
        f6 = str(tmp_path / "f6.json")
        f7 = str(tmp_path / "f7.json")
        tuner = self._process()
        with autotune(True, cache=f6), autotune(True, cache=f7):
            tuner.publish_namespaced_records("inner_only", {"k": 1})
        assert not os.path.exists(f6)
        with open(f7) as f:
            assert json.load(f)[ns_key] == {"inner_only": {"k": 1}}

    @staticmethod
    def _namespaces(path):
        with open(path) as f:
            return json.load(f)[autotuner_module._NAMESPACED_RECORDS_KEY]

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("inner_tune", [True, False])
    def test_nested_context_for_same_path_keeps_pending_namespaces(
        self, tmp_path, monkeypatch, inner_tune
    ):
        """Re-entering the same cache path keeps the outer context's unsaved
        records, whether or not the inner context saves the file itself."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        path = str(tmp_path / "cache.json")
        tuner = self._process()
        with autotune(True, cache=path):
            tuner.publish_namespaced_records("outer", {"k": 1})
            tuner.publish_namespaced_records("both", {"k": 1})
            with autotune(inner_tune, cache=path):
                assert tuner.get_namespaced_records("outer") == {"k": 1}
                tuner.publish_namespaced_records("both", {"k": 2})
            assert tuner.get_namespaced_records("both") == {"k": 2}
        assert self._namespaces(path) == {"outer": {"k": 1}, "both": {"k": 2}}

    @pytest.mark.cpu_only
    def test_alternating_nested_contexts_keep_newest_namespaces(
        self, tmp_path, monkeypatch
    ):
        """In A -> B -> A -> B nesting, leaving a context must not write the
        enclosing context's older records over a newer save of the same path."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        tuner = self._process()
        with autotune(True, cache=a):
            tuner.publish_namespaced_records("ns", {"k": "a1"})
            tuner.publish_namespaced_records("outer_a", {"k": 1})
            with autotune(True, cache=b):
                tuner.publish_namespaced_records("ns", {"k": "b1"})
                with autotune(True, cache=a):
                    assert tuner.get_namespaced_records("ns") == {"k": "a1"}
                    tuner.publish_namespaced_records("ns", {"k": "a2"})
                    with autotune(True, cache=b):
                        assert tuner.get_namespaced_records("ns") == {"k": "b1"}
                        tuner.publish_namespaced_records("ns", {"k": "b2"})
                    assert self._namespaces(b) == {"ns": {"k": "b2"}}
                    assert tuner.get_namespaced_records("ns") == {"k": "a2"}
                assert self._namespaces(a) == {"ns": {"k": "a2"}, "outer_a": {"k": 1}}
                assert tuner.get_namespaced_records("ns") == {"k": "b2"}
            assert tuner.get_namespaced_records("ns") == {"k": "a2"}
        assert self._namespaces(a) == {"ns": {"k": "a2"}, "outer_a": {"k": 1}}
        assert self._namespaces(b) == {"ns": {"k": "b2"}}

        # A publish after the nested contexts exit is the newest one.
        with autotune(True, cache=a):
            with autotune(True, cache=b), autotune(True, cache=a):
                tuner.publish_namespaced_records("ns", {"k": "a3"})
            tuner.publish_namespaced_records("ns", {"k": "a4"})
        assert self._namespaces(a)["ns"] == {"k": "a4"}

        # Records published in a nested replay context, which does not save,
        # are saved by the enclosing tuning context for that path.
        with (
            autotune(True, cache=a),
            autotune(True, cache=b),
            autotune(False, cache=a),
        ):
            tuner.publish_namespaced_records("ns", {"k": "a5"})
        assert self._namespaces(a)["ns"] == {"k": "a5"}

    @pytest.mark.cpu_only
    def test_replay_only_outer_context_keeps_namespaces_across_nested_cache(
        self, tmp_path, monkeypatch
    ):
        """A replay-only enclosing context has no cache token, so nesting
        another cache path must still suspend and restore its records."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a = str(tmp_path / "a.json")
        b = str(tmp_path / "b.json")
        missing = str(tmp_path / "missing.json")
        writer = self._process()
        writer.publish_namespaced_records("ns", {"k": "b"})
        writer.save_configs(b)

        tuner = self._process()
        with autotune(False, cache=a):
            tuner.publish_namespaced_records("ns", {"k": "a"})
            with autotune(False, cache=b):
                assert tuner.get_namespaced_records("ns") == {"k": "b"}
            assert tuner.get_namespaced_records("ns") == {"k": "a"}
            with autotune(True, cache=missing):
                assert tuner.get_namespaced_records("ns") == {}
            assert tuner.get_namespaced_records("ns") == {"k": "a"}
            assert "ns" in tuner._namespaced_views[-1].dirty

    @pytest.mark.cpu_only
    def test_exited_replay_context_does_not_override_next_context(
        self, tmp_path, monkeypatch
    ):
        """Records retained by an already-exited replay-only context must not
        be treated as an active enclosing context by a later top-level load."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a = str(tmp_path / "a.json")
        writer = self._process()
        writer.publish_namespaced_records("ns", {"k": 0})
        writer.save_configs(a)

        tuner = self._process()
        with autotune(False, cache=a):
            tuner.publish_namespaced_records("ns", {"k": 1})

        # Another writer updates the file after the replay context exited.
        writer.publish_namespaced_records("ns", {"k": 2})
        writer.save_configs(a)

        with autotune(True, cache=a):
            assert tuner.get_namespaced_records("ns") == {"k": 2}
        assert self._namespaces(a) == {"ns": {"k": 2}}

    @pytest.mark.cpu_only
    def test_clear_cache_in_replay_context_preserves_generation(
        self, tmp_path, monkeypatch
    ):
        """clear_cache() inside a replay-only context must keep its observed
        generation so a nested save succeeds unless another writer changed it."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a = str(tmp_path / "a.json")
        writer = self._process()
        self._save(writer, a, "op1", 1)

        tuner = self._process()
        with autotune(False, cache=a):
            tuner.clear_cache()
            tuner.publish_namespaced_records("ns", {"k": 1})
            with autotune(True, cache=a):
                pass
        assert self._namespaces(a) == {"ns": {"k": 1}}

        tuner2 = self._process()
        with (
            pytest.raises(RuntimeError, match="changed after it was loaded"),
            autotune(False, cache=a),
        ):
            tuner2.clear_cache()
            self._save(writer, a, "op2", 2)
            tuner2.publish_namespaced_records("ns", {"k": 2})
            with autotune(True, cache=a):
                pass

    @pytest.mark.cpu_only
    def test_nested_context_error_keeps_enclosing_namespaces(
        self, tmp_path, monkeypatch
    ):
        """An error in the body of a nested context, or while it loads its
        file, leaves the enclosing contexts' records intact."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        tuner = self._process()
        with autotune(True, cache=a):
            tuner.publish_namespaced_records("ns", {"k": 1})
            tuner.publish_namespaced_records("outer", {"k": 1})
            with (
                pytest.raises(ValueError, match="body"),
                autotune(True, cache=b),
                autotune(True, cache=a),
            ):
                tuner.publish_namespaced_records("ns", {"k": 2})
                raise ValueError("body")
            assert tuner.get_namespaced_records("ns") == {"k": 2}

            with open(b, "w") as f:
                f.write("not json")
            with pytest.raises(json.JSONDecodeError), autotune(True, cache=b):
                pass
            assert tuner.get_namespaced_records("ns") == {"k": 2}
            assert len(tuner._namespaced_views) == 1
        assert self._namespaces(a) == {"ns": {"k": 2}, "outer": {"k": 1}}

    @pytest.mark.cpu_only
    def test_nested_context_does_not_hide_another_writer(self, tmp_path, monkeypatch):
        """Unsaved records carried into a nested context for the same path are
        still checked against the file generation the outer context loaded."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        path = str(tmp_path / "cache.json")
        writer = self._process()
        writer.publish_namespaced_records("ns", {"k": 0})
        writer.save_configs(path)

        tuner = self._process()
        with (
            pytest.raises(RuntimeError, match="changed after it was loaded"),
            autotune(True, cache=path),
        ):
            tuner.publish_namespaced_records("ns", {"k": 1})
            writer.publish_namespaced_records("ns", {"k": 9})
            writer.save_configs(path)
            with autotune(True, cache=path):
                pass
        assert self._namespaces(path) == {"ns": {"k": 9}}

    @pytest.mark.cpu_only
    def test_manual_save_in_nested_context_is_not_overwritten(
        self, tmp_path, monkeypatch
    ):
        """load_configs(A), publish and save_configs(A) inside a context for B:
        the suspended context for A must not write its older record back."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        writer = self._process()
        writer.publish_namespaced_records("ns", {"k": "disk"})
        writer.save_configs(a)

        tuner = self._process()
        with autotune(True, cache=a):
            tuner.publish_namespaced_records("ns", {"k": "old"})
            tuner.publish_namespaced_records("pending", {"k": 1})
            with autotune(False, cache=b):
                assert tuner.load_configs(a)
                tuner.publish_namespaced_records("ns", {"k": "new"})
                tuner.save_configs(a)
            assert tuner.get_namespaced_records("ns") == {"k": "new"}
        # The outer context's other unsaved record is still saved.
        assert self._namespaces(a) == {"ns": {"k": "new"}, "pending": {"k": 1}}

        # An explicit load must not hide another writer's change from the
        # suspended context, whose unsaved record predates it.
        writer = self._process()
        tuner = self._process()
        with (
            pytest.raises(RuntimeError, match="changed after it was loaded"),
            autotune(True, cache=a),
        ):
            tuner.publish_namespaced_records("ns", {"k": "stale"})
            assert writer.load_configs(a)
            writer.publish_namespaced_records("ns", {"k": "external"})
            writer.save_configs(a)
            with autotune(False, cache=b):
                assert tuner.load_configs(a)
                tuner.publish_namespaced_records("other", {"k": 2})
                tuner.save_configs(a)
        assert self._namespaces(a)["ns"] == {"k": "external"}
        assert self._namespaces(a)["other"] == {"k": 2}

    @pytest.mark.cpu_only
    def test_failed_nested_save_can_be_retried(self, tmp_path, monkeypatch):
        """Records a nested context could not write are saved when its path is
        entered again, and stay out of the enclosing context's file."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        real_replace = os.replace

        def failing_replace(src, dst):
            if str(dst) == b:
                raise OSError("disk full")
            real_replace(src, dst)

        tuner = self._process()
        with autotune(True, cache=a):
            tuner.publish_namespaced_records("ns", {"k": "a"})
            with monkeypatch.context() as m:
                m.setattr(os, "replace", failing_replace)
                with (
                    pytest.raises(OSError, match="disk full"),
                    autotune(True, cache=b),
                ):
                    tuner.publish_namespaced_records("ns", {"k": "b"})
            assert tuner.get_namespaced_records("ns") == {"k": "a"}
            # A replay context sees the records but does not save them.
            with autotune(False, cache=b):
                assert tuner.get_namespaced_records("ns") == {"k": "b"}
            assert not os.path.exists(b)
            with autotune(True, cache=b):
                pass
            assert self._namespaces(b) == {"ns": {"k": "b"}}
            # Once saved, nothing is carried over to later contexts.
            with autotune(False, cache=b):
                tuner.publish_namespaced_records("ns", {"k": "replay"})
            with autotune(True, cache=b):
                assert tuner.get_namespaced_records("ns") == {"k": "b"}
        assert self._namespaces(a) == {"ns": {"k": "a"}}

        # Saving the path directly retries it too, with its own records.
        with autotune(True, cache=a):
            tuner.publish_namespaced_records("ns", {"k": "a2"})
            with monkeypatch.context() as m:
                m.setattr(os, "replace", failing_replace)
                with (
                    pytest.raises(OSError, match="disk full"),
                    autotune(True, cache=b),
                ):
                    tuner.publish_namespaced_records("ns", {"k": "b1"})
            tuner.save_configs(b)
            assert self._namespaces(b) == {"ns": {"k": "b1"}}
        assert self._namespaces(a) == {"ns": {"k": "a2"}}

        # Without a retry they are dropped with the outermost context.
        with autotune(True, cache=a), monkeypatch.context() as m:
            m.setattr(os, "replace", failing_replace)
            with (
                pytest.raises(OSError, match="disk full"),
                autotune(True, cache=b),
            ):
                tuner.publish_namespaced_records("ns", {"k": "b2"})
        with autotune(False, cache=b):
            assert tuner.get_namespaced_records("ns") == {"k": "b1"}

    @pytest.mark.cpu_only
    def test_overlapping_contexts_exit_out_of_order(self, tmp_path, monkeypatch):
        """A context that exits while one entered later on another thread is
        still running must not replace the later context's records."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        paths = {name: str(tmp_path / f"{name}.json") for name in "abc"}
        for name, path in paths.items():
            writer = self._process()
            writer.publish_namespaced_records("ns", {"k": name})
            writer.save_configs(path)

        tuner = self._process()
        with contextlib.ExitStack() as stack:
            threads = {
                name: stack.enter_context(ThreadPoolExecutor(1)) for name in paths
            }

            def enter(name, tune):
                context = autotune(tune, cache=paths[name])
                threads[name].submit(context.__enter__).result()
                return lambda: (
                    threads[name].submit(context.__exit__, None, None, None).result()
                )

            exit_a = enter("a", False)
            exit_b = enter("b", True)
            tuner.publish_namespaced_records("ns", {"k": "b2"})
            exit_c = enter("c", False)
            exit_b()
            assert tuner.get_namespaced_records("ns") == {"k": "c"}
            assert self._namespaces(paths["b"]) == {"ns": {"k": "b2"}}
            exit_c()
            assert tuner.get_namespaced_records("ns") == {"k": "a"}

            # The outermost context's records are not resumed after it exited.
            exit_b = enter("b", False)
            exit_a()
            exit_b()
            assert tuner.get_namespaced_records("ns") == {"k": "b2"}
        assert self._namespaces(paths["a"]) == {"ns": {"k": "a"}}
        assert self._namespaces(paths["c"]) == {"ns": {"k": "c"}}

    @pytest.mark.cpu_only
    def test_context_exits_while_other_exits_are_saving(self, tmp_path, monkeypatch):
        """A context stays active until its exit save is done: another exit
        meanwhile must not drop the view it resumes."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        paths = {name: str(tmp_path / f"{name}.json") for name in "abc"}
        tuner = self._process()
        saving = {paths[n]: threading.Event() for n in "ab"}
        resume = {paths[n]: threading.Event() for n in "ab"}
        real_save = tuner._save_configs

        def paused_save(path, view):
            saving[path].set()
            assert resume[path].wait(30)
            real_save(path, view)

        monkeypatch.setattr(tuner, "_save_configs", paused_save)
        with contextlib.ExitStack() as stack:
            threads = {n: stack.enter_context(ThreadPoolExecutor(1)) for n in "abc"}
            contexts = {n: autotune(n != "c", cache=paths[n]) for n in "abc"}

            def leave(name):
                return threads[name].submit(contexts[name].__exit__, None, None, None)

            for name in "ab":
                threads[name].submit(contexts[name].__enter__).result(30)
                tuner.publish_namespaced_records("ns", {"k": name})
            threads["c"].submit(contexts["c"].__enter__).result(30)
            exits = {}
            for name in "ab":
                exits[name] = leave(name)
                assert saving[paths[name]].wait(30)
            leave("c").result(30)
            for name in "ba":
                resume[paths[name]].set()
                exits[name].result(30)
        assert self._namespaces(paths["a"]) == {"ns": {"k": "a"}}
        assert self._namespaces(paths["b"]) == {"ns": {"k": "b"}}
        assert [view.active for view in tuner._namespaced_views] == [False]

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("republish", [False, True])
    @pytest.mark.parametrize("clear", [False, True])
    def test_changes_during_save_are_kept(
        self, tmp_path, monkeypatch, nested, republish, clear
    ):
        """clear_cache() or a publication while a save writes the file must
        not be undone, or taken for saved, when the save finishes."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        tuner = self._process()
        real_replace = os.replace

        def replace_after_change(src, dst):
            monkeypatch.setattr(os, "replace", real_replace)
            if clear:
                tuner.clear_cache()
            if republish:
                tuner.publish_namespaced_records("ns", {"k": 2})
            real_replace(src, dst)

        with autotune(True, cache=a):
            tuner.publish_namespaced_records("ns", {"k": 1})
            with autotune(False, cache=b) if nested else contextlib.nullcontext():
                monkeypatch.setattr(os, "replace", replace_after_change)
                tuner.save_configs(a)
                assert self._namespaces(a) == {"ns": {"k": 1}}
            if republish and not nested:
                expected = {"k": 2}
            else:
                # In the nested case the publication belongs to b.
                expected = {} if clear else {"k": 1}
            assert tuner.get_namespaced_records("ns") == expected
        # The file keeps the saved record unless a newer one was published.
        assert self._namespaces(a) == {"ns": expected or {"k": 1}}

    @pytest.mark.cpu_only
    def test_context_entered_during_save_keeps_its_records(self, tmp_path, monkeypatch):
        """A save finishes for the file it wrote, not for a context that
        another thread entered meanwhile."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        tuner = self._process()
        inner = autotune(True, cache=b)
        real_replace = os.replace
        with ThreadPoolExecutor(1) as thread:

            def enter_b():
                inner.__enter__()
                tuner.publish_namespaced_records("ns", {"k": "b"})

            def replace_after_entry(src, dst):
                monkeypatch.setattr(os, "replace", real_replace)
                thread.submit(enter_b).result(30)
                real_replace(src, dst)

            with autotune(True, cache=a):
                tuner.publish_namespaced_records("ns", {"k": "a"})
                monkeypatch.setattr(os, "replace", replace_after_entry)
                tuner.save_configs(a)
                assert "ns" in tuner._namespaced_views[-1].dirty
                thread.submit(inner.__exit__, None, None, None).result(30)
                assert tuner.get_namespaced_records("ns") == {"k": "a"}
                assert not tuner._namespaced_views[-1].dirty
        assert self._namespaces(a) == {"ns": {"k": "a"}}
        assert self._namespaces(b) == {"ns": {"k": "b"}}

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("fail", [False, True])
    def test_context_entered_during_load_keeps_its_own_records(
        self, tmp_path, monkeypatch, fail
    ):
        """A context whose file is still loading is already active: records of
        one entered meanwhile on another thread stay separate from its own."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        for path, ns in ((a, "from_a"), (b, "from_b")):
            writer = self._process()
            writer.publish_namespaced_records(ns, {"k": 1})
            writer.save_configs(path)

        tuner = self._process()
        inner = autotune(True, cache=b)
        real_parse = autotuner_module._parse_saved_config_entries
        with ThreadPoolExecutor(1) as thread:

            def parse_after_entry(configs):
                monkeypatch.setattr(
                    autotuner_module, "_parse_saved_config_entries", real_parse
                )
                thread.submit(inner.__enter__).result(30)
                if fail:
                    raise ValueError("bad entry")
                return real_parse(configs)

            monkeypatch.setattr(
                autotuner_module, "_parse_saved_config_entries", parse_after_entry
            )
            with (
                pytest.raises(ValueError, match="bad entry")
                if fail
                else contextlib.nullcontext(),
                autotune(True, cache=a),
            ):
                assert tuner.get_namespaced_records("from_b") == {"k": 1}
                assert tuner.get_namespaced_records("from_a") == {}
                tuner.publish_namespaced_records("new_b", {"k": 2})
                thread.submit(inner.__exit__, None, None, None).result(30)
                assert tuner.get_namespaced_records("from_a") == {"k": 1}
                tuner.publish_namespaced_records("new_a", {"k": 3})
            if fail:
                assert tuner.get_namespaced_records("from_b") == {"k": 1}
                thread.submit(inner.__exit__, None, None, None).result(30)
        assert [view.active for view in tuner._namespaced_views] == [False]
        saved_a, saved_b = {"from_a": {"k": 1}}, {"from_b": {"k": 1}}
        if not fail:
            saved_a["new_a"] = {"k": 3}
            saved_b["new_b"] = {"k": 2}
        assert self._namespaces(a) == saved_a
        assert self._namespaces(b) == saved_b

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("nested", [False, True])
    def test_tactic_save_does_not_hide_another_writer(
        self, tmp_path, monkeypatch, nested
    ):
        """Saving only tactics keeps another writer's records in the file, but
        must not make this context's older records count as current."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        path, other = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        writer = self._process()
        writer.publish_namespaced_records("ns", {"k": 1})
        writer.save_configs(path)

        tuner = self._process()
        with (
            pytest.raises(RuntimeError, match="changed after it was loaded"),
            autotune(True, cache=path),
        ):
            writer.publish_namespaced_records("ns", {"k": "external"})
            writer.save_configs(path)
            with autotune(False, cache=other) if nested else contextlib.nullcontext():
                self._save(tuner, path, "op1", 1)
            tuner.publish_namespaced_records("ns", {"k": "stale"})
        assert self._namespaces(path) == {"ns": {"k": "external"}}
        assert self._saved(path) == {self._key("op1"): 1}

        # Another writer's tactics alone are no conflict.
        tuner = self._process()
        with autotune(True, cache=path):
            writer.load_configs(path)
            self._save(writer, path, "op2", 2)
            self._save(tuner, path, "op3", 3)
            tuner.publish_namespaced_records("ns", {"k": "mine"})
        assert self._namespaces(path) == {"ns": {"k": "mine"}}
        assert len(self._saved(path)) == 3

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("after_context", [False, True])
    def test_export_after_repeated_nested_contexts(
        self, tmp_path, monkeypatch, after_context
    ):
        """A file this process saved several times is not another writer's."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        tuner = self._process()
        with autotune(True, cache=a):
            for value in range(3):
                with autotune(True, cache=b):
                    tuner.publish_namespaced_records("inner", {"k": value})
            tuner.publish_namespaced_records("outer", {"k": 1})
            if not after_context:
                tuner.save_configs(b)
        if after_context:
            tuner.publish_namespaced_records("outer", {"k": 1})
            tuner.save_configs(b)
        assert self._namespaces(a) == {"outer": {"k": 1}}
        assert self._namespaces(b) == {"inner": {"k": 2}, "outer": {"k": 1}}

    @pytest.mark.cpu_only
    def test_published_records_create_no_other_files(self, tmp_path, monkeypatch):
        """Records belong to one file: contexts for other files that changed
        nothing do not save."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b, c = (str(tmp_path / f"{name}.json") for name in "abc")
        tuner = self._process()
        with autotune(True, cache=a), autotune(True, cache=b):
            tuner.publish_namespaced_records("ns", {"k": 1})
            with autotune(True, cache=c):
                pass
        assert self._namespaces(b) == {"ns": {"k": 1}}
        assert not os.path.exists(a)
        assert not os.path.exists(c)

        tuner = self._process()
        with autotune(True, cache=a), autotune(False, cache=c):
            tuner.publish_namespaced_records("ns", {"k": 1})
        assert not os.path.exists(a)

    @pytest.mark.cpu_only
    def test_failed_save_inside_replay_context_can_be_retried(
        self, tmp_path, monkeypatch
    ):
        """An enclosing replay context never saves, so it must not take the
        unsaved records of a failed save with it."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")

        def failing_replace(src, dst):
            raise OSError("disk full")

        tuner = self._process()
        with autotune(True, cache=b):
            with autotune(False, cache=a):
                with monkeypatch.context() as m:
                    m.setattr(os, "replace", failing_replace)
                    with (
                        pytest.raises(OSError, match="disk full"),
                        autotune(True, cache=a),
                    ):
                        tuner.publish_namespaced_records("ns", {"k": 1})
                assert tuner.get_namespaced_records("ns") == {"k": 1}
            with autotune(True, cache=a):
                assert tuner.get_namespaced_records("ns") == {"k": 1}
        assert self._namespaces(a) == {"ns": {"k": 1}}
        assert not os.path.exists(b)

    @pytest.mark.cpu_only
    def test_failed_save_can_be_retried_after_enclosing_context_exits(
        self, tmp_path, monkeypatch
    ):
        """The retry writes the records of the failed save, not the pending
        ones of an enclosing context for another file."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        writer = self._process()
        writer.publish_namespaced_records("ns", {"k": "committed"})
        writer.save_configs(b)

        def failing_replace(src, dst):
            raise OSError("disk full")

        tuner = self._process()
        with autotune(False, cache=a):
            tuner.publish_namespaced_records("ns", {"k": "a"})
            with monkeypatch.context() as m:
                m.setattr(os, "replace", failing_replace)
                with (
                    pytest.raises(OSError, match="disk full"),
                    autotune(True, cache=b),
                ):
                    tuner.publish_namespaced_records("other", {"k": "b"})
        tuner.save_configs(b)
        assert self._namespaces(b) == {"ns": {"k": "committed"}, "other": {"k": "b"}}

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("after_context", [False, True])
    @pytest.mark.parametrize("nested_tunes", [False, True])
    def test_export_keeps_newer_records_of_nested_context(
        self, tmp_path, monkeypatch, nested_tunes, after_context
    ):
        """Older records of the enclosing context must not replace those of an
        exited nested one, saved or not."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        tuner = self._process()
        with autotune(True, cache=a):
            tuner.publish_namespaced_records("ns", {"k": "older"})
            with autotune(nested_tunes, cache=b):
                tuner.publish_namespaced_records("ns", {"k": "newer"})
            if not after_context:
                tuner.save_configs(b)
        if after_context:
            tuner.save_configs(b)
        assert self._namespaces(a) == {"ns": {"k": "older"}}
        assert self._namespaces(b) == {"ns": {"k": "newer"}}

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("retry", ["exit", "direct"])
    def test_failed_nested_save_hands_over_its_generation(
        self, tmp_path, monkeypatch, retry
    ):
        """A context that shows another file can still save the records of a
        nested one that has read a newer version of its own file."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        p, q = str(tmp_path / "p.json"), str(tmp_path / "q.json")
        for path in (p, q):
            self._process().save_configs(path)

        def failing_replace(src, dst):
            raise OSError("disk full")

        tuner = self._process()
        with autotune(True, cache=p):
            assert tuner.load_configs(q)
            writer = AutoTuner()
            assert writer.load_configs(p)
            self._save(writer, p, "op", 1)
            with monkeypatch.context() as m:
                m.setattr(os, "replace", failing_replace)
                with pytest.raises(OSError, match="disk full"), autotune(True, cache=p):
                    tuner.publish_namespaced_records("ns", {"k": 1})
            if retry == "direct":
                tuner.save_configs(p)
                assert self._namespaces(p) == {"ns": {"k": 1}}
        assert self._namespaces(p) == {"ns": {"k": 1}}

    @pytest.mark.cpu_only
    def test_failed_nested_load_keeps_records_to_save(self, tmp_path, monkeypatch):
        """A context that could not load its file does not make the records
        published before it older than those of the file."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        writer = self._process()
        writer.publish_namespaced_records("ns", {"k": 0})
        writer.save_configs(b)

        def failing_load(f):
            raise PermissionError("locked")

        tuner = self._process()
        with autotune(False, cache=a):
            assert tuner.load_configs(b)
            tuner.publish_namespaced_records("ns", {"k": 1})
            with monkeypatch.context() as m:
                m.setattr(json, "load", failing_load)
                with (
                    pytest.raises(PermissionError, match="locked"),
                    autotune(True, cache=b),
                ):
                    pass
            tuner.save_configs(b)
        assert self._namespaces(b) == {"ns": {"k": 1}}

    @pytest.mark.cpu_only
    def test_failed_nested_save_does_not_hide_another_writer(
        self, tmp_path, monkeypatch
    ):
        """The enclosing context must not write back a record that it loaded
        and another writer has removed since."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, q = str(tmp_path / "a.json"), str(tmp_path / "q.json")
        writer = self._process()
        writer.save_configs(q)
        writer.publish_namespaced_records("ns", {"k": 1})
        writer.save_configs(a)

        def failing_replace(src, dst):
            raise OSError("disk full")

        tuner = self._process()
        with (
            pytest.raises(RuntimeError, match="one writer per cache path"),
            autotune(True, cache=a),
        ):
            with open(a) as f:
                configs = json.load(f)
            configs[autotuner_module._NAMESPACED_RECORDS_KEY] = {}
            configs[autotuner_module._CACHE_GENERATION_KEY] = "another writer"
            with open(a, "w") as f:
                json.dump(configs, f)
            with monkeypatch.context() as m:
                m.setattr(os, "replace", failing_replace)
                with pytest.raises(OSError, match="disk full"), autotune(True, cache=a):
                    assert tuner.load_configs(q)
                    tuner.publish_namespaced_records("ns2", {"k": 2})
        assert self._namespaces(a) == {}

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("fail", [False, True])
    @pytest.mark.parametrize("older", [None, "ns", "extra"])
    @pytest.mark.parametrize("after_context", [False, True])
    def test_enclosing_context_that_loaded_the_nested_file(
        self, tmp_path, monkeypatch, fail, older, after_context
    ):
        """A direct save writes what the nested context saved or could not
        save, not older records of the context that had loaded the file."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        writer = self._process()
        writer.publish_namespaced_records("ns", {"k": "committed"})
        writer.save_configs(b)

        def failing_replace(src, dst):
            raise OSError("disk full")

        tuner = self._process()
        with autotune(False, cache=a):
            assert tuner.load_configs(b)
            if older:
                tuner.publish_namespaced_records(older, {"k": "older"})
            with monkeypatch.context() as m:
                if fail:
                    m.setattr(os, "replace", failing_replace)
                with (
                    pytest.raises(OSError, match="disk full")
                    if fail
                    else contextlib.nullcontext(),
                    autotune(True, cache=b),
                ):
                    tuner.publish_namespaced_records("other", {"k": "nested"})
            if not after_context:
                tuner.save_configs(b)
        if after_context:
            tuner.save_configs(b)
        expected = {"ns": {"k": "committed"}, "other": {"k": "nested"}}
        if older == "extra":
            expected["extra"] = {"k": "older"}
        assert self._namespaces(b) == expected

    @pytest.mark.cpu_only
    def test_kept_records_are_not_replaced_by_older_ones(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        tuner = self._process()
        with autotune(False, cache=b), autotune(False, cache=a):
            with autotune(False, cache=b):
                tuner.publish_namespaced_records("ns", {"k": "b, older"})
            tuner.publish_namespaced_records("ns", {"k": "a"})
        tuner.save_configs(a)
        assert self._namespaces(a) == {"ns": {"k": "a"}}

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("retry_first", [False, True])
    def test_records_published_after_failed_nested_save_are_saved(
        self, tmp_path, monkeypatch, retry_first
    ):
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b, c = (str(tmp_path / f"{name}.json") for name in "abc")

        def failing_replace(src, dst):
            raise OSError("disk full")

        tuner = self._process()
        with autotune(False, cache=a), monkeypatch.context() as m:
            m.setattr(os, "replace", failing_replace)
            with pytest.raises(OSError, match="disk full"), autotune(True, cache=b):
                tuner.publish_namespaced_records("ns", {"k": "old"})
                tuner.publish_namespaced_records("other", {"k": 1})
        if retry_first:
            tuner.save_configs(b)
        tuner.publish_namespaced_records("ns", {"k": "new"})
        tuner.save_configs(b)
        assert self._namespaces(b) == {"ns": {"k": "new"}, "other": {"k": 1}}
        # The file is still this process's own for a later context.
        with autotune(True, cache=c):
            tuner.publish_namespaced_records("later", {"k": 2})
            tuner.save_configs(b)
        assert self._namespaces(b)["later"] == {"k": 2}

    @pytest.mark.cpu_only
    def test_exit_out_of_order_keeps_latest_generation(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b, c = (str(tmp_path / f"{name}.json") for name in "abc")
        tuner = self._process()
        outer, inner = autotune(True, cache=a), autotune(True, cache=b)
        with ThreadPoolExecutor(1) as thread:
            outer.__enter__()
            tuner.publish_namespaced_records("outer", {"k": 0})
            tuner.save_configs(c)
            thread.submit(inner.__enter__).result(30)
            tuner.publish_namespaced_records("ns", {"k": 1})
            tuner.save_configs(c)
            outer.__exit__(None, None, None)
            tuner.publish_namespaced_records("ns", {"k": 2})
            tuner.save_configs(c)
            thread.submit(inner.__exit__, None, None, None).result(30)
        assert self._namespaces(c) == {"outer": {"k": 0}, "ns": {"k": 2}}

    @pytest.mark.cpu_only
    def test_outer_save_reaches_nested_context_that_loaded_its_file(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        tuner = self._process()
        outer, inner = autotune(True, cache=b), autotune(True, cache=a)
        with ThreadPoolExecutor(1) as thread:
            outer.__enter__()
            tuner.publish_namespaced_records("x", {"k": 0})
            tuner.save_configs(b)
            tuner.publish_namespaced_records("y", {"k": 0})
            thread.submit(inner.__enter__).result(30)
            assert tuner.load_configs(b)
            tuner.publish_namespaced_records("ns", {"k": 1})
            outer.__exit__(None, None, None)
            tuner.save_configs(b)
            thread.submit(inner.__exit__, None, None, None).result(30)
        assert self._namespaces(b) == {"x": {"k": 0}, "y": {"k": 0}, "ns": {"k": 1}}

    @pytest.mark.cpu_only
    def test_outer_save_keeps_newer_records_of_nested_context(
        self, tmp_path, monkeypatch
    ):
        """A context that exits before the one nested in it saves its older
        records, which must not count as the newer ones."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        path = str(tmp_path / "cache.json")
        tuner = self._process()
        outer, inner = autotune(True, cache=path), autotune(True, cache=path)
        with ThreadPoolExecutor(1) as thread:
            outer.__enter__()
            tuner.publish_namespaced_records("ns", {"k": 1})
            thread.submit(inner.__enter__).result(30)
            tuner.publish_namespaced_records("ns", {"k": 2})
            outer.__exit__(None, None, None)
            assert tuner.get_namespaced_records("ns") == {"k": 2}
            thread.submit(inner.__exit__, None, None, None).result(30)
        assert self._namespaces(path) == {"ns": {"k": 2}}

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("change", [None, "publish", "clear"])
    def test_same_path_context_entered_during_save(self, tmp_path, monkeypatch, change):
        """Records that a context inherits while they are being saved count as
        saved there too, unless it changed them."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        path = str(tmp_path / "cache.json")
        tuner = self._process()
        inner = autotune(True, cache=path)
        real_replace = os.replace
        with ThreadPoolExecutor(1) as thread:

            def replace_after_entry(src, dst):
                monkeypatch.setattr(os, "replace", real_replace)
                thread.submit(inner.__enter__).result(30)
                if change == "publish":
                    tuner.publish_namespaced_records("ns", {"k": 2})
                elif change == "clear":
                    tuner.clear_cache()
                real_replace(src, dst)

            with autotune(True, cache=path):
                tuner.publish_namespaced_records("ns", {"k": 1})
                monkeypatch.setattr(os, "replace", replace_after_entry)
                tuner.save_configs(path)
                expected = {None: {"k": 1}, "publish": {"k": 2}, "clear": {}}[change]
                assert tuner.get_namespaced_records("ns") == expected
                thread.submit(inner.__exit__, None, None, None).result(30)
        assert self._namespaces(path) == {"ns": expected or {"k": 1}}

    @pytest.mark.cpu_only
    def test_clear_cache_during_save_keeps_new_winners_dirty(
        self, tmp_path, monkeypatch
    ):
        """As many winners after the clear as before the save must not make
        the save take them for written."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        tuner = self._process()
        before, after = (
            AutoTuner._get_cache_key(op, FakeRunnerA(), self.PROFILE, _TUNING_CONFIG)
            for op in ("before", "after")
        )
        path = str(tmp_path / "cache.json")
        real_replace = os.replace

        def replace_after_clear(src, dst):
            monkeypatch.setattr(os, "replace", real_replace)
            tuner.clear_cache()
            tuner._cache_profile_result(after, None, _TUNING_CONFIG, 2, {})
            real_replace(src, dst)

        with autotune(True, cache=path):
            tuner._cache_profile_result(before, None, _TUNING_CONFIG, 1, {})
            monkeypatch.setattr(os, "replace", replace_after_clear)
            tuner.save_configs(path)
        # The exit saves only if the winner still counts as unsaved.
        assert self._saved(path) == {self._key("before"): 1, self._key("after"): 2}

    @pytest.mark.cpu_only
    def test_other_file_loaded_in_nested_context_stays_there(
        self, tmp_path, monkeypatch
    ):
        """The enclosing context for the same path keeps its own records."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, c = str(tmp_path / "a.json"), str(tmp_path / "c.json")
        for path, ns in ((a, "from_a"), (c, "from_c")):
            writer = self._process()
            writer.publish_namespaced_records(ns, {"k": 1})
            writer.save_configs(path)

        tuner = self._process()
        with autotune(True, cache=a):
            tuner.publish_namespaced_records("unsaved", {"k": 2})
            with autotune(False, cache=a):
                assert tuner.load_configs(c)
                tuner.publish_namespaced_records("inner", {"k": 3})
            assert tuner.get_namespaced_records("from_c") == {}
            assert tuner.get_namespaced_records("unsaved") == {"k": 2}
        assert self._namespaces(a) == {
            "from_a": {"k": 1},
            "unsaved": {"k": 2},
            "inner": {"k": 3},
        }

    @pytest.mark.cpu_only
    def test_failed_nested_load_keeps_enclosing_records(self, tmp_path):
        path = str(tmp_path / "cache.json")
        tuner = self._process()
        with autotune(False, cache=path):
            tuner.publish_namespaced_records("ns", {"k": 1})
            with open(path, "w") as f:
                f.write("not json")
            with pytest.raises(json.JSONDecodeError), autotune(True, cache=path):
                pass
            assert tuner.get_namespaced_records("ns") == {"k": 1}

    @pytest.mark.cpu_only
    def test_failed_load_does_not_hide_another_writer(self, tmp_path, monkeypatch):
        """A file that was not loaded is not one this context has seen."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        path = str(tmp_path / "cache.json")
        tuner = self._process()
        tuner.publish_namespaced_records("ns", {"k": 0})
        tuner.save_configs(path)
        with open(path) as f:
            content = json.load(f)
        content[autotuner_module._NAMESPACED_RECORDS_KEY] = "invalid"
        content[autotuner_module._CACHE_GENERATION_KEY] = "external"
        with (
            pytest.raises(RuntimeError, match="changed after it was loaded"),
            autotune(True, cache=path),
        ):
            tuner.publish_namespaced_records("ns", {"k": 1})
            with open(path, "w") as f:
                json.dump(content, f)
            with pytest.raises(ValueError, match="must be a JSON object"):
                tuner.load_configs(path)
        with open(path) as f:
            assert json.load(f) == content

    @pytest.mark.cpu_only
    def test_nested_save_reaches_context_that_loaded_another_file(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        paths = {name: str(tmp_path / f"{name}.json") for name in "abc"}
        for name, path in paths.items():
            writer = self._process()
            writer.publish_namespaced_records("ns", {"k": name})
            writer.save_configs(path)

        tuner = self._process()
        with autotune(True, cache=paths["a"]):
            assert tuner.load_configs(paths["c"])
            with autotune(True, cache=paths["b"]):
                assert tuner.load_configs(paths["a"])
                tuner.publish_namespaced_records("ns", {"k": "new"})
                tuner.save_configs(paths["a"])
            assert tuner.get_namespaced_records("ns") == {"k": "new"}
        assert self._namespaces(paths["a"]) == {"ns": {"k": "new"}}
        assert self._namespaces(paths["b"]) == {"ns": {"k": "b"}}

    @pytest.mark.cpu_only
    def test_load_during_save_is_kept(self, tmp_path, monkeypatch):
        """A save does not put its records over those load_configs() read from
        another file while it wrote."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, c = str(tmp_path / "a.json"), str(tmp_path / "c.json")
        writer = self._process()
        writer.publish_namespaced_records("ns", {"k": "c"})
        writer.save_configs(c)

        tuner = self._process()
        real_replace = os.replace

        def replace_after_load(src, dst):
            monkeypatch.setattr(os, "replace", real_replace)
            assert tuner.load_configs(c)
            real_replace(src, dst)

        with autotune(True, cache=a):
            tuner.publish_namespaced_records("ns", {"k": "a"})
            monkeypatch.setattr(os, "replace", replace_after_load)
            tuner.save_configs(a)
            assert tuner.get_namespaced_records("ns") == {"k": "c"}
        assert self._namespaces(a) == {"ns": {"k": "a"}}

    @pytest.mark.cpu_only
    def test_suspended_load_of_another_file_keeps_own_generation(
        self, tmp_path, monkeypatch
    ):
        """Loading another file in a context that gets suspended meanwhile must
        not make the context's own file look changed."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        paths = {name: str(tmp_path / f"{name}.json") for name in "abc"}
        for name, path in paths.items():
            writer = self._process()
            writer.publish_namespaced_records(name, {"k": 1})
            writer.save_configs(path)

        tuner = self._process()
        other = autotune(False, cache=paths["c"])
        real_load = json.load

        with ThreadPoolExecutor(1) as thread, autotune(True, cache=paths["b"]):

            def load_after_entry(f):
                monkeypatch.setattr(json, "load", real_load)
                configs = real_load(f)
                thread.submit(other.__enter__).result(30)
                return configs

            monkeypatch.setattr(json, "load", load_after_entry)
            assert tuner.load_configs(paths["a"])
            assert tuner.get_namespaced_records("c") == {"k": 1}
            thread.submit(other.__exit__, None, None, None).result(30)
            assert tuner.get_namespaced_records("a") == {"k": 1}
            tuner.publish_namespaced_records("new", {"k": 2})
        saved = self._namespaces(paths["b"])
        assert saved["b"] == {"k": 1}
        assert saved["new"] == {"k": 2}

    @pytest.mark.cpu_only
    def test_clear_cache_during_load_is_kept(self, tmp_path, monkeypatch):
        """A load must not bring back records that clear_cache() removed, or
        drop records published after it."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        path = str(tmp_path / "cache.json")
        writer = self._process()
        writer.publish_namespaced_records("ns", {"k": 1})
        writer.save_configs(path)

        tuner = self._process()
        real_parse = autotuner_module._parse_saved_config_entries

        def parse_after_clear(configs):
            tuner.clear_cache()
            tuner.publish_namespaced_records("new", {"k": 2})
            return real_parse(configs)

        monkeypatch.setattr(
            autotuner_module, "_parse_saved_config_entries", parse_after_clear
        )
        with autotune(True, cache=path):
            assert tuner.get_namespaced_records("ns") == {}
            assert tuner.get_namespaced_records("new") == {"k": 2}
        assert self._namespaces(path) == {"ns": {"k": 1}, "new": {"k": 2}}

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("in_context", [False, True])
    def test_context_entered_during_explicit_load(
        self, tmp_path, monkeypatch, in_context
    ):
        """load_configs() fills the view it was called for, not that of a
        context another thread entered during the load."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        writer = self._process()
        writer.publish_namespaced_records("from_a", {"k": 1})
        writer.save_configs(a)

        tuner = self._process()
        inner = autotune(True, cache=b)
        real_parse = autotuner_module._parse_saved_config_entries
        with (
            ThreadPoolExecutor(1) as thread,
            autotune(False, cache=a) if in_context else contextlib.nullcontext(),
        ):

            def enter_b():
                inner.__enter__()
                tuner.publish_namespaced_records("new_b", {"k": 2})

            def parse_after_entry(configs):
                monkeypatch.setattr(
                    autotuner_module, "_parse_saved_config_entries", real_parse
                )
                thread.submit(enter_b).result(30)
                return real_parse(configs)

            monkeypatch.setattr(
                autotuner_module, "_parse_saved_config_entries", parse_after_entry
            )
            assert tuner.load_configs(a)
            thread.submit(inner.__exit__, None, None, None).result(30)
            if in_context:
                assert tuner.get_namespaced_records("from_a") == {"k": 1}
        assert self._namespaces(b) == {"new_b": {"k": 2}}

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("after_context", [False, True])
    def test_records_saved_outside_a_context_are_saved(
        self, tmp_path, monkeypatch, after_context
    ):
        """They need no further single-writer check until published again."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        path = str(tmp_path / "cache.json")
        tuner = self._process()
        if after_context:
            with autotune(False, cache=str(tmp_path / "other.json")):
                pass
        tuner.publish_namespaced_records("ns", {"k": 1})
        tuner.save_configs(path)
        writer = self._process()
        assert writer.load_configs(path)
        writer.publish_namespaced_records("ns2", {"k": 2})
        writer.save_configs(path)
        tuner.save_configs(path)
        assert self._namespaces(path) == {"ns": {"k": 1}, "ns2": {"k": 2}}

    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "bad",
        [{"skip_ops": 1}, {"tuning_buckets": (1, "a")}],
        ids=lambda b: next(iter(b)),
    )
    def test_rejected_argument_leaves_no_active_context(self, tmp_path, bad):
        tuner = self._process()
        with pytest.raises(TypeError), autotune(True, cache=str(tmp_path / "a"), **bad):
            pass
        assert [view.active for view in tuner._namespaced_views] == [False]
        assert not tuner._get_skip_ops_stack()

    @pytest.mark.cpu_only
    def test_clear_cache_in_nested_context_drops_enclosing_namespaces(
        self, tmp_path, monkeypatch
    ):
        """Records cleared inside a nested context do not come back when it
        exits; only what is published after the clear is saved."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        a, b = str(tmp_path / "a.json"), str(tmp_path / "b.json")
        tuner = self._process()
        with autotune(True, cache=a):
            tuner.publish_namespaced_records("cleared", {"k": 1})
            with autotune(True, cache=b):
                tuner.publish_namespaced_records("cleared", {"k": 1})
                tuner.clear_cache()
                tuner.publish_namespaced_records("inner", {"k": 2})
            assert tuner.get_namespaced_records("cleared") == {}
            tuner.publish_namespaced_records("outer", {"k": 3})
        assert self._namespaces(a) == {"outer": {"k": 3}}
        assert self._namespaces(b) == {"inner": {"k": 2}}

        # Records published after a clear in a replay context can be saved by
        # a nested tuning context for the same path.
        with autotune(True, cache=a), autotune(False, cache=b):
            tuner.clear_cache()
            tuner.publish_namespaced_records("inner", {"k": 4})
            with autotune(True, cache=b):
                pass
        assert self._namespaces(b) == {"inner": {"k": 4}}

        # The same when the replay context is the outermost one.
        with autotune(False, cache=b):
            tuner.clear_cache()
            tuner.publish_namespaced_records("inner", {"k": 5})
            with autotune(True, cache=b):
                pass
        assert self._namespaces(b) == {"inner": {"k": 5}}

    @pytest.mark.cpu_only
    def test_clear_cache_inside_context_allows_namespaced_save(
        self, tmp_path, monkeypatch
    ):
        """clear_cache() inside autotune(True, cache=path) must not discard the
        active context's observed generation and break a namespaced save."""
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
        )
        path = str(tmp_path / "cache.json")
        self._save(self._process(), path, "op1", 1)

        tuner = self._process()
        with autotune(True, cache=path):
            tuner.clear_cache()
            tuner.publish_namespaced_records("ns", {"k": 1})
        with open(path) as f:
            data = json.load(f)
        assert data[autotuner_module._NAMESPACED_RECORDS_KEY]["ns"] == {"k": 1}

        # A real external write between clear_cache() and exit is still caught.
        tuner = self._process()
        with (
            pytest.raises(RuntimeError, match="changed after it was loaded"),
            autotune(True, cache=path),
        ):
            tuner.clear_cache()
            self._save(self._process(), path, "op2", 2)
            tuner.publish_namespaced_records("ns", {"k": 2})

    @pytest.mark.cpu_only
    def test_blocklist_loaded_after_cache_applies_on_save_without_lookup(
        self, tmp_path
    ):
        """A blocklist loaded after load_configs() must drop listed loaded
        entries during save_configs() even before any lookup happens."""
        path = str(tmp_path / "cache.json")
        writer = self._process()
        self._save(writer, path, "op1", 1)
        self._save(writer, path, "op2", 5)

        loader = self._process()
        assert loader.load_configs(path)

        listing = tmp_path / "blocklist.json"
        listing.write_text(json.dumps({"invalid_tactics": {"op1::FakeRunnerA": [1]}}))
        loader._blocklist.load(str(listing))

        loader.save_configs(path)
        assert self._saved(path) == {self._key("op2"): 5}

        # If another writer re-tuned op1 to a permitted tactic, keep it.
        other = self._process()
        assert other.load_configs(path)
        self._save(other, path, "op1", 2)
        loader2 = self._process()
        assert loader2.load_configs(path)
        loader2._blocklist.load(str(listing))
        loader2.save_configs(path)
        assert self._saved(path) == {self._key("op1"): 2, self._key("op2"): 5}

        # A saved-only winner (never loaded via load_configs) is also dropped
        # once a late blocklist lists its tactic.
        path2 = str(tmp_path / "saved_only.json")
        saver = self._process()
        self._save(saver, path2, "op1", 1)
        self._save(saver, path2, "op2", 5)
        saver._blocklist.load(str(listing))
        saver.save_configs(path2)
        assert self._saved(path2) == {self._key("op2"): 5}

    @pytest.mark.cpu_only
    def test_permitted_entry_replaces_blocklisted_one_on_save(self, tmp_path):
        """A permitted entry loaded from another file replaces the one the
        blocklist drops from this file, but a key another writer removed from
        this file stays removed."""
        path, other = str(tmp_path / "cache.json"), str(tmp_path / "other.json")
        listing = tmp_path / "blocklist.json"
        listing.write_text(json.dumps({"invalid_tactics": {"op1::FakeRunnerA": [1]}}))
        self._save(self._process(), other, "op1", 2)

        for removed_by_another_writer in (False, True):
            tuner = self._process()
            self._save(tuner, path, "op1", 1)
            assert tuner.load_configs(path)
            assert tuner.load_configs(other)
            tuner._blocklist.load(str(listing))
            if removed_by_another_writer:
                with open(path) as f:
                    data = json.load(f)
                del data[self._key("op1")]
                with open(path, "w") as f:
                    json.dump(data, f)
            tuner.save_configs(path)
            expected = {} if removed_by_another_writer else {self._key("op1"): 2}
            assert self._saved(path) == expected


# ---------------------------------------------------------------------------
# Tests: file cache key collision (reproduces GitHub issue #3363)
# ---------------------------------------------------------------------------


class TestFileCacheKeyCollision:
    """Verify that runners differing only in extras do not collide in file cache.

    This reproduces the bug where TrtllmGemmRunner with use_8x4_sf_layout=True
    and use_8x4_sf_layout=False produce the same file cache key, causing the
    wrong tactic to be loaded from a persistent cache file.
    """

    def setup_method(self):
        AutoTuner._instance = None
        self.tuner = AutoTuner.get()

    def teardown_method(self):
        AutoTuner._instance = None

    @pytest.mark.cpu_only
    def test_different_extras_produce_different_file_keys(self):
        """Two entries with same op/runner/profile but different extras must not collide."""
        runner = FakeRunnerA(value=1)
        profile = ((128, 3584), (3584, 7168))

        # Simulate two cache entries that differ only in extras
        # (e.g. use_8x4_sf_layout=True vs False)
        _populate_cache(self.tuner, runner, "fp4_gemm", profile, 42, extras=(True,))
        _populate_cache(self.tuner, runner, "fp4_gemm", profile, 17, extras=(False,))

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            self.tuner.save_configs(tmp_path)

            with open(tmp_path, "r") as f:
                data = json.load(f)

            configs = _config_entries(data)
            # BUG: without fix, only 1 entry (collision). With fix, 2 entries.
            assert len(configs) == 2, (
                f"Expected 2 distinct file cache entries but got {len(configs)}. "
                f"Entries with different extras collided in the file key."
            )
        finally:
            os.unlink(tmp_path)

    @pytest.mark.cpu_only
    def test_save_load_roundtrip_with_extras(self):
        """Save two entries with different extras, load them back, verify both are found."""
        runner = FakeRunnerA(value=1)
        profile = ((128, 3584), (3584, 7168))

        _populate_cache(self.tuner, runner, "fp4_gemm", profile, 42, extras=(True,))
        _populate_cache(self.tuner, runner, "fp4_gemm", profile, 17, extras=(False,))

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            self.tuner.save_configs(tmp_path)
            self.tuner.clear_cache()
            self.tuner.load_configs(tmp_path)

            # Both entries should be in _file_configs, not just one
            assert len(self.tuner._file_configs) == 2, (
                f"Expected 2 file_configs entries but got {len(self.tuner._file_configs)}. "
                f"One entry was overwritten due to key collision."
            )
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Tests: autotune(cache=...) context manager
# ---------------------------------------------------------------------------


class TestAutotuneCache:
    def setup_method(self):
        AutoTuner._instance = None

    def teardown_method(self):
        AutoTuner._instance = None

    @pytest.mark.cpu_only
    def test_autotune_cache_loads_on_entry(self):
        """autotune(cache=path) should load configs from the file on entry."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"('op1', 'FakeRunnerA', ((1, 2),), ())": ["FakeRunnerA", 7]}, f)
            tmp_path = f.name

        try:
            tuner = AutoTuner.get()
            assert len(tuner._file_configs) == 0

            with autotune(False, cache=tmp_path):
                assert len(tuner._file_configs) == 1
        finally:
            os.unlink(tmp_path)

    @pytest.mark.cpu_only
    def test_autotune_cache_saves_on_exit_when_tuning(self):
        """autotune(True, cache=path) should save configs on exit."""
        tmp_dir = tempfile.mkdtemp()
        tmp_path = os.path.join(tmp_dir, "cache.json")

        try:
            tuner = AutoTuner.get()
            runner = FakeRunnerA(value=1)
            _populate_cache(tuner, runner, "op1", ((1, 2),), tactic=5)

            with autotune(True, cache=tmp_path):
                pass  # configs already in cache from _populate_cache

            # Verify file was written
            with open(tmp_path, "r") as f:
                data = json.load(f)
            configs = _config_entries(data)
            assert len(configs) == 1
            entry = list(configs.values())[0]
            assert entry == ["FakeRunnerA", 5]
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            os.rmdir(tmp_dir)

    @pytest.mark.cpu_only
    def test_autotune_cache_no_save_when_not_tuning(self):
        """autotune(False, cache=path) should NOT save on exit."""
        # Write a valid JSON file with a known marker config
        tmp_dir = tempfile.mkdtemp()
        tmp_path = os.path.join(tmp_dir, "cache.json")
        marker_data = {"marker_key": ["MarkerRunner", 99]}
        with open(tmp_path, "w") as f:
            json.dump(marker_data, f)

        try:
            tuner = AutoTuner.get()
            runner = FakeRunnerA(value=1)
            _populate_cache(tuner, runner, "op1", ((1, 2),), tactic=5)

            with autotune(False, cache=tmp_path):
                pass

            # File should NOT have been overwritten (tune_mode=False)
            # It should still contain only the original marker data
            with open(tmp_path, "r") as f:
                data = json.load(f)
            assert data == marker_data
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            os.rmdir(tmp_dir)

    @pytest.mark.cpu_only
    def test_autotune_cache_nonexistent_file_creates_on_exit(self):
        """First run: cache file doesn't exist yet, should be created on exit."""
        tmp_dir = tempfile.mkdtemp()
        cache_path = os.path.join(tmp_dir, "new_cache.json")

        try:
            assert not os.path.exists(cache_path)

            tuner = AutoTuner.get()
            runner = FakeRunnerA(value=1)
            _populate_cache(tuner, runner, "op1", ((1, 2),), tactic=9)

            with autotune(True, cache=cache_path):
                pass

            # File should now exist with the config
            assert os.path.exists(cache_path)
            with open(cache_path, "r") as f:
                data = json.load(f)
            assert len(_config_entries(data)) == 1
        finally:
            if os.path.exists(cache_path):
                os.unlink(cache_path)
            os.rmdir(tmp_dir)

    @pytest.mark.cpu_only
    def test_autotune_cold_cache_hint(self, tmp_path, monkeypatch):
        """Only tuning against a missing cache file logs the persistence hint."""
        calls = []
        monkeypatch.setattr(autotuner_module, "_log_cold_cache_hint", calls.append)
        cache_path = str(tmp_path / "cache.json")

        with autotune(False, cache=cache_path):
            pass
        assert calls == []

        with autotune(True, cache=cache_path):
            pass
        assert calls == [os.path.abspath(cache_path)]

        with open(cache_path, "w") as f:
            json.dump({}, f)
        with autotune(True, cache=cache_path):
            pass
        assert len(calls) == 1

    @pytest.mark.cpu_only
    def test_autotune_v2_cold_store_hint(self, tmp_path, monkeypatch):
        """Tuning into an empty managed store logs the hint; replay does not."""
        from flashinfer.autotune_cache import autotune_v2

        calls = []
        monkeypatch.setattr(autotuner_module, "_log_cold_cache_hint", calls.append)
        root = tmp_path / "store"

        with autotune_v2(mode="replay", cache_root=root, cache_scope="context"):
            pass
        assert calls == []

        with autotune_v2(cache_root=root, cache_scope="context"):
            pass
        assert calls == [str(root)]

    @pytest.mark.cpu_only
    def test_autotune_cache_no_cache_param(self):
        """autotune() without cache= should behave as before (no file I/O)."""
        tuner = AutoTuner.get()
        assert len(tuner._file_configs) == 0

        with autotune(True):
            pass

        # No file configs loaded, no errors
        assert len(tuner._file_configs) == 0

    @pytest.mark.cpu_only
    def test_full_workflow_tune_then_inference(self):
        """End-to-end: autotune(True, cache=) then autotune(False, cache=)."""
        tmp_dir = tempfile.mkdtemp()
        tmp_path = os.path.join(tmp_dir, "cache.json")

        try:
            # Phase 1: Tune and save
            tuner = AutoTuner.get()
            runner = FakeRunnerA(value=42)
            profile = ((128, 4096),)
            _populate_cache(tuner, runner, "e2e_op", profile, tactic=13)

            with autotune(True, cache=tmp_path):
                pass

            # Phase 2: Fresh tuner, load and use cached configs
            AutoTuner._instance = None
            tuner2 = AutoTuner.get()

            with autotune(False, cache=tmp_path):
                is_hit, runner_id, tactic, _ = tuner2.search_cache(
                    "e2e_op", [runner], profile, _TUNING_CONFIG
                )
                assert is_hit
                assert tactic == 13
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            os.rmdir(tmp_dir)

    @pytest.mark.cpu_only
    def test_incremental_cache_across_blocks(self):
        """Multiple autotune(True, cache=) blocks should accumulate configs."""
        tmp_dir = tempfile.mkdtemp()
        tmp_path = os.path.join(tmp_dir, "cache.json")

        try:
            runner_a = FakeRunnerA(value=1)
            runner_b = FakeRunnerB(value=2)

            # Block 1: tune op1
            tuner = AutoTuner.get()
            _populate_cache(tuner, runner_a, "op1", ((1, 2),), tactic=10)
            with autotune(True, cache=tmp_path):
                pass

            with open(tmp_path, "r") as f:
                data = json.load(f)
            assert len(_config_entries(data)) == 1

            # Block 2: tune op2 (should merge with op1)
            _populate_cache(tuner, runner_b, "op2", ((3, 4),), tactic=20)
            with autotune(True, cache=tmp_path):
                pass

            with open(tmp_path, "r") as f:
                data = json.load(f)
            # Should have both op1 (from loaded file) and op2 (from profiling)
            assert len(_config_entries(data)) == 2
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            os.rmdir(tmp_dir)

    @pytest.mark.cpu_only
    def test_cache_hit_skips_profiling_during_tune(self):
        """Loaded configs should be used even during autotune(True), skipping profiling."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            # Create a cache file with a known config
            tuner = AutoTuner.get()
            runner = FakeRunnerA(value=1)
            profile = ((10, 20),)
            _populate_cache(tuner, runner, "op1", profile, tactic=42)
            tuner.save_configs(tmp_path)

            # Reset tuner
            AutoTuner._instance = None
            tuner2 = AutoTuner.get()

            # Use autotune(True, cache=) — should load and hit, not re-profile
            with autotune(True, cache=tmp_path):
                is_hit, runner_id, tactic, _ = tuner2.search_cache(
                    "op1", [runner], profile, _TUNING_CONFIG
                )
                assert is_hit
                assert tactic == 42
                # Should be in _file_configs, not profiling_cache
                assert len(tuner2.profiling_cache) == 0
                assert len(tuner2._file_configs) == 1
        finally:
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Atomic write tests
# ---------------------------------------------------------------------------


class TestAtomicWrite:
    """Tests that save_configs uses atomic writes (tempfile + rename)."""

    def setup_method(self):
        AutoTuner._instance = None

    def teardown_method(self):
        AutoTuner._instance = None

    @pytest.mark.cpu_only
    def test_save_does_not_leave_partial_file_on_success(self):
        """After a successful save, only the target file should exist (no temp files)."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = os.path.join(tmp_dir, "configs.json")
            tuner = AutoTuner.get()
            runner = FakeRunnerA(value=1)
            profile = ((4, 8),)
            _populate_cache(tuner, runner, "op1", profile, tactic=5)
            tuner.save_configs(target)

            # Target file should exist and be valid JSON
            assert os.path.isfile(target)
            with open(target, "r") as f:
                data = json.load(f)
            assert len(_config_entries(data)) == 1

            # No temp files should remain in the directory
            files = os.listdir(tmp_dir)
            assert files == ["configs.json"], f"Unexpected files: {files}"

    @pytest.mark.cpu_only
    def test_save_creates_parent_directories(self):
        """save_configs should create intermediate directories."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = os.path.join(tmp_dir, "sub", "dir", "configs.json")
            tuner = AutoTuner.get()
            runner = FakeRunnerA(value=1)
            profile = ((4, 8),)
            _populate_cache(tuner, runner, "op1", profile, tactic=5)
            tuner.save_configs(target)
            assert os.path.isfile(target)

    @pytest.mark.cpu_only
    def test_save_is_atomic_for_concurrent_readers(self):
        """A reader should never see a partially-written file.

        We verify this by checking that the file is always valid JSON,
        even when re-saved multiple times.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = os.path.join(tmp_dir, "configs.json")
            tuner = AutoTuner.get()

            # First save
            runner = FakeRunnerA(value=1)
            _populate_cache(tuner, runner, "op1", ((4, 8),), tactic=5)
            tuner.save_configs(target)

            # Second save (overwrites atomically)
            _populate_cache(tuner, runner, "op2", ((16, 32),), tactic=7)
            tuner.save_configs(target)

            # File should be valid JSON with 2 entries
            with open(target, "r") as f:
                data = json.load(f)
            assert len(_config_entries(data)) == 2

    @pytest.mark.cpu_only
    def test_save_merges_with_existing_file(self):
        """save_configs re-reads the disk file and merges entries."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = os.path.join(tmp_dir, "configs.json")

            # Write a pre-existing config entry on disk
            existing = {"('old_op', 'OldRunner', ((1, 1),))": ["OldRunner", 0]}
            with open(target, "w") as f:
                json.dump(existing, f)

            tuner = AutoTuner.get()
            runner = FakeRunnerA(value=1)
            _populate_cache(tuner, runner, "op1", ((4, 8),), tactic=5)
            tuner.save_configs(target)

            with open(target, "r") as f:
                data = json.load(f)
            configs = _config_entries(data)
            # Should contain both the old disk entry and the new in-memory one
            assert len(configs) == 2
            assert "('old_op', 'OldRunner', ((1, 1),))" in configs


# ---------------------------------------------------------------------------
# Thread safety tests
# ---------------------------------------------------------------------------


class TestThreadSafety:
    """Tests for thread-safe AutoTuner operations."""

    def setup_method(self):
        AutoTuner._instance = None

    def teardown_method(self):
        AutoTuner._instance = None

    @pytest.mark.cpu_only
    def test_singleton_is_thread_safe(self):
        """Multiple threads calling AutoTuner.get() should get the same instance."""
        import threading

        results = []
        barrier = threading.Barrier(10)

        def get_instance():
            barrier.wait()
            results.append(id(AutoTuner.get()))

        threads = [threading.Thread(target=get_instance) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # All threads should get the same singleton instance
        assert len(set(results)) == 1

    @pytest.mark.cpu_only
    def test_concurrent_search_cache(self):
        """Multiple threads reading from search_cache should not crash."""
        import threading

        tuner = AutoTuner.get()
        runner = FakeRunnerA(value=1)
        profile = ((4, 8),)
        _populate_cache(tuner, runner, "op1", profile, tactic=5)

        errors = []
        barrier = threading.Barrier(10)

        def do_search():
            try:
                barrier.wait()
                for _ in range(100):
                    is_hit, _, tactic, _ = tuner.search_cache(
                        "op1", [runner], profile, _TUNING_CONFIG
                    )
                    assert is_hit
                    assert tactic == 5
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=do_search) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Errors in threads: {errors}"

    @pytest.mark.cpu_only
    def test_concurrent_load_and_search(self):
        """One thread loading configs while others search should not crash."""
        import threading

        tuner = AutoTuner.get()
        runner = FakeRunnerA(value=1)
        profile = ((4, 8),)

        # Create a cache file
        _populate_cache(tuner, runner, "op1", profile, tactic=5)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            tmp_path = f.name
        try:
            tuner.save_configs(tmp_path)

            errors = []
            barrier = threading.Barrier(6)

            def do_load():
                try:
                    barrier.wait()
                    for _ in range(20):
                        tuner.load_configs(tmp_path)
                except Exception as e:
                    errors.append(e)

            def do_search():
                try:
                    barrier.wait()
                    for _ in range(100):
                        tuner.search_cache("op1", [runner], profile, _TUNING_CONFIG)
                except Exception as e:
                    errors.append(e)

            threads = [threading.Thread(target=do_load)] + [
                threading.Thread(target=do_search) for _ in range(5)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert len(errors) == 0, f"Errors in threads: {errors}"
        finally:
            os.unlink(tmp_path)

    @pytest.mark.cpu_only
    def test_autotune_mode_flag_thread_safety(self):
        """Concurrent autotune() contexts should not corrupt is_tuning_mode.

        Uses reference counting: is_tuning_mode stays True as long as at
        least one autotune(True) context is active, and returns to False
        once all have exited.
        """
        import threading

        tuner = AutoTuner.get()
        errors = []
        barrier = threading.Barrier(5)

        def run_autotune():
            try:
                barrier.wait()
                for _ in range(50):
                    with autotune(True):
                        pass
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=run_autotune) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # After all threads complete, tuning mode should be restored to False
        assert not tuner.is_tuning_mode, "is_tuning_mode was not properly restored"
        assert tuner._active_tuning_contexts == 0, "reference count leak"
        assert len(errors) == 0, f"Errors in threads: {errors}"


# ---------------------------------------------------------------------------
# Metadata compatibility: hard vs soft mismatch, cache healing
# ---------------------------------------------------------------------------


_FAKE_META = {
    "flashinfer_version": "0.6.13",
    "cuda_version": "13.0",
    "cublas_version": "13.0.2",
    "cudnn_version": "92101",
    "cudnn_frontend_version": "1.14.1",
    "gpu": "NVIDIA B200",
}

_OLD_KEY = "('old_op', 'FakeRunnerA', ((1, 1),))"


def _write_cache_file(path, metadata):
    data = {_METADATA_KEY: metadata} if metadata is not None else {}
    data[_OLD_KEY] = ("FakeRunnerA", 3)
    with open(path, "w") as f:
        json.dump(data, f)


def _read_cache_file(path):
    with open(path, "r") as f:
        return json.load(f)


class _RecordingHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


class TestClassifyMetadataMismatches:
    @pytest.mark.cpu_only
    def test_exact_match(self):
        hard, soft = autotuner_module._classify_metadata_mismatches(
            dict(_FAKE_META), dict(_FAKE_META)
        )
        assert hard == {} and soft == {}

    @pytest.mark.cpu_only
    def test_wildcard_matches_anything(self):
        saved = dict(_FAKE_META, cudnn_version="*")
        hard, soft = autotuner_module._classify_metadata_mismatches(saved, _FAKE_META)
        assert hard == {} and soft == {}

    @pytest.mark.cpu_only
    def test_definite_conflict_is_hard(self):
        saved = dict(_FAKE_META, cudnn_version="91900")
        hard, soft = autotuner_module._classify_metadata_mismatches(saved, _FAKE_META)
        assert set(hard) == {"cudnn_version"} and soft == {}

    @pytest.mark.cpu_only
    def test_unknown_is_soft(self):
        saved = dict(_FAKE_META, cudnn_version="unknown")
        hard, soft = autotuner_module._classify_metadata_mismatches(saved, _FAKE_META)
        assert hard == {} and set(soft) == {"cudnn_version"}

    @pytest.mark.cpu_only
    def test_stringified_none_is_soft(self):
        saved = dict(_FAKE_META, cudnn_version="None")
        hard, soft = autotuner_module._classify_metadata_mismatches(saved, _FAKE_META)
        assert hard == {} and set(soft) == {"cudnn_version"}

    @pytest.mark.cpu_only
    def test_missing_key_is_soft(self):
        saved = dict(_FAKE_META)
        del saved["cudnn_frontend_version"]
        hard, soft = autotuner_module._classify_metadata_mismatches(saved, _FAKE_META)
        assert hard == {} and set(soft) == {"cudnn_frontend_version"}

    @pytest.mark.cpu_only
    def test_unknown_matches_unknown(self):
        saved = dict(_FAKE_META, cudnn_version="unknown")
        current = dict(_FAKE_META, cudnn_version="unknown")
        hard, soft = autotuner_module._classify_metadata_mismatches(saved, current)
        assert hard == {} and soft == {}

    @pytest.mark.cpu_only
    def test_extra_saved_key_ignored(self):
        saved = dict(_FAKE_META, future_field="whatever")
        hard, soft = autotuner_module._classify_metadata_mismatches(saved, _FAKE_META)
        assert hard == {} and soft == {}

    @pytest.mark.cpu_only
    def test_hard_and_soft_split(self):
        saved = dict(_FAKE_META, cudnn_version="unknown", gpu="NVIDIA H100")
        hard, soft = autotuner_module._classify_metadata_mismatches(saved, _FAKE_META)
        assert set(hard) == {"gpu"} and set(soft) == {"cudnn_version"}

    @pytest.mark.cpu_only
    def test_non_dict_metadata_is_all_soft(self):
        hard, soft = autotuner_module._classify_metadata_mismatches(
            "garbage", _FAKE_META
        )
        assert hard == {} and set(soft) == set(_FAKE_META)


class TestSoftwareUpgrade:
    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "hard, expected",
        [
            ({"flashinfer_version": ("0.7.3", "0.7.8")}, True),
            ({"cudnn_version": ("92000", "92900")}, True),
            # A non-version fingerprint changes alongside an upgrade.
            (
                {
                    "flashinfer_version": ("0.7.3", "0.7.8"),
                    "cutlass_dsl_version": ("dsl==4.8.0", "dsl==4.9.0"),
                },
                True,
            ),
            ({"cutlass_dsl_version": ("dsl==4.8.0", "dsl==4.9.0")}, False),
            ({"flashinfer_version": ("0.7.8", "0.7.3")}, False),
            (
                {
                    "flashinfer_version": ("0.7.3", "0.7.8"),
                    "cudnn_version": ("92900", "92000"),
                },
                False,
            ),
            (
                {
                    "flashinfer_version": ("0.7.3", "0.7.8"),
                    "gpu": ("NVIDIA H100", "NVIDIA B200"),
                },
                False,
            ),
            ({}, False),
        ],
    )
    def test_classification(self, hard, expected):
        assert autotuner_module._is_software_upgrade(hard) is expected


class TestMetadataCompatibility:
    def setup_method(self):
        AutoTuner._instance = None
        self.tuner = AutoTuner.get()

    def teardown_method(self):
        AutoTuner._instance = None

    @pytest.fixture(autouse=True)
    def _fixed_current_meta(self, monkeypatch):
        monkeypatch.setattr(
            autotuner_module, "_collect_metadata", lambda: dict(_FAKE_META)
        )

    def _populate_new_entry(self):
        _populate_cache(self.tuner, FakeRunnerA(), "new_op", ((4, 8),), tactic=5)

    @pytest.mark.cpu_only
    def test_corrupt_metadata_rejected_on_load_then_healed_on_save(self):
        """A file whose _metadata is not a dict (corruption) must be rejected
        gracefully on load — not crash — and replaced on save."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "configs.json")
            _write_cache_file(path, "not-a-dict")

            assert self.tuner.load_configs(path) is False
            assert self.tuner._file_configs == {}

            self._populate_new_entry()
            self.tuner.save_configs(path)

            data = _read_cache_file(path)
            assert data[_METADATA_KEY] == _FAKE_META
            assert _OLD_KEY not in data

    @pytest.mark.cpu_only
    def test_soft_mismatch_rejected_on_load_then_healed_on_save(self):
        """A cache poisoned with cudnn_version="unknown" is ignored, but the
        next save replaces it with fresh configs + real metadata."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "configs.json")
            _write_cache_file(path, dict(_FAKE_META, cudnn_version="unknown"))

            assert self.tuner.load_configs(path) is False
            assert self.tuner._file_configs == {}

            self._populate_new_entry()
            self.tuner.save_configs(path)

            data = _read_cache_file(path)
            assert data[_METADATA_KEY] == _FAKE_META
            assert _OLD_KEY not in data
            assert len(_config_entries(data)) == 1

            AutoTuner._instance = None
            tuner2 = AutoTuner.get()
            assert tuner2.load_configs(path) is True
            assert len(tuner2._file_configs) == 1

    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "conflict",
        [
            {"cudnn_version": "92200"},  # newer than the current stack
            {"flashinfer_version": "0.7.0", "cudnn_version": "91900"},
            {"gpu": "NVIDIA H100"},
            {"gpu": "NVIDIA H100", "flashinfer_version": "0.6.0"},
        ],
    )
    def test_hard_mismatch_rejected_on_load_and_never_overwritten(self, conflict):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "configs.json")
            saved_meta = dict(_FAKE_META, **conflict)
            _write_cache_file(path, saved_meta)

            assert self.tuner.load_configs(path) is False
            assert self.tuner._file_configs == {}

            self._populate_new_entry()
            self.tuner.save_configs(path)

            data = _read_cache_file(path)
            assert data[_METADATA_KEY] == saved_meta
            assert _OLD_KEY in data
            assert len(_config_entries(data)) == 1

    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        "older",
        [
            {"flashinfer_version": "0.6.12"},
            {"flashinfer_version": "0.6.13rc1", "cudnn_version": "92000"},
            {"cudnn_frontend_version": "1.14.0"},
        ],
    )
    def test_upgrade_rejected_on_load_then_replaced_on_save(self, older):
        """A file this deployment wrote before an upgrade is never served
        again; replacing it stops every later boot from re-tuning."""
        handler = _RecordingHandler()
        autotuner_module.logger.addHandler(handler)
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                path = os.path.join(tmp_dir, "configs.json")
                _write_cache_file(path, dict(_FAKE_META, **older))

                assert self.tuner.load_configs(path) is False
                assert self.tuner._file_configs == {}

                self._populate_new_entry()
                self.tuner.save_configs(path)

                data = _read_cache_file(path)
                assert data[_METADATA_KEY] == _FAKE_META
                assert _OLD_KEY not in data
                assert len(_config_entries(data)) == 1

                AutoTuner._instance = None
                assert AutoTuner.get().load_configs(path) is True
        finally:
            autotuner_module.logger.removeHandler(handler)
        (warning,) = (r for r in handler.records if r.levelno == logging.WARNING)
        assert "Ignoring all 1 cached configs" in warning.getMessage()
        assert "next save replaces the file" in warning.getMessage()

    @pytest.mark.cpu_only
    def test_autotune_context_replaces_cache_after_upgrade(self):
        """With a fixed cache path, the run after an upgrade tunes once and
        the run after that is served from the file again."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "configs.json")
            _write_cache_file(path, dict(_FAKE_META, flashinfer_version="0.6.12"))

            with autotune(True, cache=path):
                self._populate_new_entry()

            AutoTuner._instance = None
            tuner2 = AutoTuner.get()
            with autotune(False, cache=path):
                assert len(tuner2._file_configs) == 1

    @pytest.mark.cpu_only
    def test_missing_metadata_key_is_healed_on_save(self):
        """Files from flashinfer versions predating a metadata field are
        rejected on load but replaced (not stranded) on save."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "configs.json")
            old_meta = dict(_FAKE_META)
            del old_meta["cudnn_frontend_version"]
            _write_cache_file(path, old_meta)

            assert self.tuner.load_configs(path) is False

            self._populate_new_entry()
            self.tuner.save_configs(path)

            data = _read_cache_file(path)
            assert data[_METADATA_KEY] == _FAKE_META
            assert _OLD_KEY not in data

    @pytest.mark.cpu_only
    def test_matching_metadata_merges_and_preserves_record(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "configs.json")
            _write_cache_file(path, dict(_FAKE_META))

            assert self.tuner.load_configs(path) is True
            assert len(self.tuner._file_configs) == 1

            self._populate_new_entry()
            self.tuner.save_configs(path)

            data = _read_cache_file(path)
            assert data[_METADATA_KEY] == _FAKE_META
            assert _OLD_KEY in data
            assert len(_config_entries(data)) == 2

    @pytest.mark.cpu_only
    def test_wildcard_metadata_loads(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "configs.json")
            _write_cache_file(path, dict(_FAKE_META, cudnn_version="*"))
            assert self.tuner.load_configs(path) is True
            assert len(self.tuner._file_configs) == 1

    @pytest.mark.cpu_only
    def test_autotune_context_heals_poisoned_cache(self):
        """End-to-end regression for the poisoned-cache deadlock: previously
        the exit save was suppressed on any metadata mismatch, so a file
        with cudnn_version="unknown" was never read NOR overwritten and
        every future process re-autotuned from scratch."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "configs.json")
            _write_cache_file(path, dict(_FAKE_META, cudnn_version="unknown"))

            with autotune(True, cache=path):
                self._populate_new_entry()

            data = _read_cache_file(path)
            assert data[_METADATA_KEY] == _FAKE_META
            assert _OLD_KEY not in data
            assert len(_config_entries(data)) == 1

            AutoTuner._instance = None
            tuner2 = AutoTuner.get()
            with autotune(False, cache=path):
                assert len(tuner2._file_configs) == 1

    @pytest.mark.cpu_only
    def test_mismatch_warning_logged_once_per_process(self):
        handler = _RecordingHandler()
        tuner_logger = autotuner_module.logger
        tuner_logger.addHandler(handler)
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                for name in ("a.json", "b.json", "c.json"):
                    path = os.path.join(tmp_dir, name)
                    _write_cache_file(path, dict(_FAKE_META, cudnn_version="unknown"))
                    assert self.tuner.load_configs(path) is False
        finally:
            tuner_logger.removeHandler(handler)

        warnings = tuple(
            r
            for r in handler.records
            if r.levelno == logging.WARNING
            and "different environment" in r.getMessage()
        )
        assert len(warnings) == 1
        # Repeats are demoted to DEBUG; the dedup state records the severity.
        assert self.tuner._warned_cache_mismatch == {"soft"}


class TestCudnnVersionDetection:
    @pytest.mark.cpu_only
    def test_falls_back_to_cudnn_frontend(self, monkeypatch):
        monkeypatch.setattr(torch.backends.cudnn, "version", lambda: None)
        fake = types.SimpleNamespace(backend_version=lambda: 92101)
        monkeypatch.setitem(sys.modules, "cudnn", fake)
        assert autotuner_module._get_cudnn_backend_version() == "92101"

    @pytest.mark.cpu_only
    def test_prefers_torch_report(self, monkeypatch):
        monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91900)
        fake = types.SimpleNamespace(backend_version=lambda: 92101)
        monkeypatch.setitem(sys.modules, "cudnn", fake)
        assert autotuner_module._get_cudnn_backend_version() == "91900"

    @pytest.mark.cpu_only
    def test_unknown_when_undeterminable(self, monkeypatch):
        monkeypatch.setattr(torch.backends.cudnn, "version", lambda: None)
        monkeypatch.setitem(sys.modules, "cudnn", None)
        assert autotuner_module._get_cudnn_backend_version() == "unknown"

    @pytest.mark.cpu_only
    def test_never_records_stringified_none(self, monkeypatch):
        monkeypatch.setattr(torch.backends.cudnn, "version", lambda: None)
        monkeypatch.setitem(sys.modules, "cudnn", None)
        meta = autotuner_module._collect_metadata()
        assert meta["cudnn_version"] == "unknown"
