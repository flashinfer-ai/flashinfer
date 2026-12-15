"""CPU tests for context-level max_candidates and declarative tactic overrides."""

import json
import threading

import pytest
import torch

from flashinfer.autotune_cache import ReplayCoverage, autotune_v2
from flashinfer.autotuner import (
    AutoTuner,
    DynamicTensorSpec,
    TunableRunner,
    TuningConfig,
    autotune,
    autotune_max_candidates,
    make_bucket_mapper,
)
from flashinfer.tactics_blocklist import TacticsBlocklist

pytestmark = pytest.mark.cpu_only


class _RankedRunner(TunableRunner):
    def __init__(self, tactics, ranked=None, *, valid_set=None, extras=()):
        self.tactics = list(tactics)
        self.ranked = None if ranked is None else list(ranked)
        self._valid_set = None if valid_set is None else set(valid_set)
        self._extras = extras

    def get_cache_key_extras(self, inputs):
        return self._extras

    def get_valid_tactics(self, inputs, profile):
        return list(self.tactics)

    def rank_tactics_heuristic(self, inputs, profile, tactics):
        if self.ranked is None:
            return None
        return [t for t in self.ranked if t in tactics]

    def validate_tactic(self, inputs, tactic):
        if self._valid_set is None:
            return True
        return tactic in self._valid_set

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        return inputs[0]


class _AltRunner(_RankedRunner):
    """Distinct runner class name for multi-runner precedence tests."""


class _LegacyRunner(TunableRunner):
    """Runner without rank_tactics_heuristic or validate_tactic overrides."""

    def __init__(self, tactics=(0, 1, 2)):
        self.tactics = list(tactics)

    def get_valid_tactics(self, inputs, profile):
        return list(self.tactics)

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        return inputs[0]


@pytest.fixture
def tuner_env(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
    monkeypatch.delenv("FLASHINFER_AUTOTUNE_MAX_CANDIDATES", raising=False)
    monkeypatch.delenv("FLASHINFER_TACTIC_OVERRIDES", raising=False)
    fake_meta = lambda: {"gpu": "TestGPU", "flashinfer_version": "0.0.test"}
    monkeypatch.setattr("flashinfer.autotuner.autotuner._collect_metadata", fake_meta)
    monkeypatch.setattr("flashinfer.tactics_blocklist._collect_metadata", fake_meta)
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    profiled: list[tuple[TunableRunner, object]] = []

    def _profile(self, runner, inputs, tactic, config, **kwargs):
        profiled.append((runner, tactic))
        if isinstance(tactic, int):
            return 1.0 + (tactic if tactic >= 0 else 100.0)
        return 1.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", _profile)
    return tuner, profiled


def _dynamic_config(buckets=(16, 64, 128)):
    return TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=buckets,
                map_to_tuning_buckets=make_bucket_mapper(buckets),
            ),
        )
    )


# ---------------------------------------------------------------------------
# Context-level max_candidates
# ---------------------------------------------------------------------------


def test_autotune_max_candidates_context_and_nesting(tuner_env, monkeypatch):
    tuner, profiled = tuner_env
    runner = _RankedRunner(list(range(30)), ranked=list(range(29, -1, -1)))

    assert autotune_max_candidates() == 16
    with autotune(True, max_candidates=4):
        assert autotune_max_candidates() == 4
        with autotune(True):
            assert autotune_max_candidates() == 4
            with autotune(True, max_candidates=0):
                assert autotune_max_candidates() is None
                assert AutoTuner._profiling_policy(TuningConfig())[-2:] == (
                    "candidate_search",
                    "full",
                )
            assert autotune_max_candidates() == 4
            assert "candidate_search" not in AutoTuner._profiling_policy(TuningConfig())
        selected = tuner.choose_one(
            "ctx_budget_op", [runner], TuningConfig(), [torch.zeros(4, 8)]
        )
    assert autotune_max_candidates() == 16
    assert selected == (runner, 26)
    assert sorted(t for _, t in profiled) == [26, 27, 28, 29]

    # Full search via max_candidates=0 retunes shortlisted cache entry.
    profiled.clear()
    with autotune(True, max_candidates=0):
        selected_full = tuner.choose_one(
            "ctx_budget_op", [runner], TuningConfig(), [torch.zeros(4, 8)]
        )
    assert selected_full == (runner, 0)
    assert len(profiled) == 30

    # Context max_candidates overrides env var, then restores it on exit.
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_MAX_CANDIDATES", "6")
    assert autotune_max_candidates() == 6
    with autotune(False, max_candidates=2):
        assert autotune_max_candidates() == 2
    assert autotune_max_candidates() == 6


@pytest.mark.parametrize("bad", [-1, True, False, 1.5, "4"])
def test_autotune_max_candidates_validation(tuner_env, bad):
    tuner, _ = tuner_env
    with (
        pytest.raises(ValueError, match="max_candidates"),
        autotune(True, max_candidates=bad),
    ):
        pass
    assert not tuner.is_tuning_mode
    assert autotune_max_candidates() == 16


def test_autotune_max_candidates_thread_isolation(tuner_env):
    barrier = threading.Barrier(2)
    observed: dict[str, int | None] = {}

    def worker():
        with autotune(False, max_candidates=3):
            barrier.wait()
            observed["worker"] = autotune_max_candidates()
            barrier.wait()

    t = threading.Thread(target=worker)
    t.start()
    try:
        with autotune(False, max_candidates=9):
            barrier.wait()
            observed["main"] = autotune_max_candidates()
            barrier.wait()
    finally:
        t.join()

    assert observed == {"main": 9, "worker": 3}
    assert autotune_max_candidates() == 16


def test_autotune_max_candidates_applies_to_rank_tactics(tuner_env):
    tuner, profiled = tuner_env
    runner = _RankedRunner(list(range(25)), ranked=list(range(24, -1, -1)))
    with autotune(True, max_candidates=5):
        shortlist = tuner.rank_tactics(
            "rank_budget_op", [runner], TuningConfig(), [torch.zeros(4, 8)], k=3
        )
    assert shortlist == [20, 21, 22]
    assert sorted(t for _, t in profiled) == [20, 21, 22, 23, 24]


def test_legacy_runner_backwards_compatible(tuner_env):
    tuner, profiled = tuner_env
    runner = _LegacyRunner(list(range(24)))
    with autotune(True, max_candidates=4):
        assert tuner.choose_one(
            "legacy_op", [runner], TuningConfig(), [torch.zeros(4, 8)]
        ) == (runner, 0)
    assert len(profiled) == 24


# ---------------------------------------------------------------------------
# Declarative tactic overrides
# ---------------------------------------------------------------------------


def test_declarative_override_skips_profiling_and_beats_cache(tuner_env, tmp_path):
    tuner, profiled = tuner_env
    r1 = _RankedRunner([0, 1, 2, 3])
    r2 = _AltRunner([10, 11, 12])
    cfg = _dynamic_config((16, 64))
    inp16 = [torch.zeros(16, 8)]
    inp64 = [torch.zeros(64, 8)]

    # First tune normally so both buckets exist in memory cache with r1 tactic=0.
    with autotune(True):
        assert tuner.choose_one("gemm_op", [r1, r2], cfg, inp16) == (r1, 0)
    assert len(profiled) > 0
    profiled.clear()

    # Pin ONLY bucket 64 to _AltRunner tactic 12 via declarative JSON file.
    override_path = tmp_path / "overrides.json"
    override_path.write_text(
        json.dumps(
            {
                "_metadata": {"gpu": "TestGPU"},
                "overrides": [
                    {
                        "op": "gemm_op",
                        "runner": "_AltRunner",
                        "profile": [[64, 8]],
                        "tactic": 12,
                    }
                ],
            }
        )
    )

    with autotune(False, tactic_overrides=override_path):
        assert tuner.choose_one("gemm_op", [r1, r2], cfg, inp16) == (r1, 0)
        assert tuner.choose_one("gemm_op", [r1, r2], cfg, inp64) == (r2, 12)
    assert profiled == []

    # Context exited: override is popped; bucket 64 reverts to cached r1 tactic 0.
    assert tuner.choose_one("gemm_op", [r1, r2], cfg, inp64) == (r1, 0)

    # Clear cache and enter tuning mode with bucket 64 overridden:
    # bucket 16 is profiled, bucket 64 is skipped completely, and save_configs
    # must NOT persist the override.
    tuner.clear_cache()
    cache_path = str(tmp_path / "tuned.json")
    with autotune(True, cache=cache_path, tactic_overrides=override_path):
        assert tuner.choose_one("gemm_op", [r1, r2], cfg, inp64) == (r2, 12)
    # Only bucket 16 (not 64) was profiled.
    assert len(profiled) == len(r1.tactics) + len(r2.tactics)
    saved = json.loads((tmp_path / "tuned.json").read_text())
    saved_entries = {k: v for k, v in saved.items() if not k.startswith("_")}
    assert len(saved_entries) == 1
    assert all("64" not in k for k in saved_entries)


def test_override_specificity_and_nested_precedence(tuner_env):
    tuner, profiled = tuner_env
    r1 = _RankedRunner([0, 1, 2], extras=("bf16",))
    r2 = _AltRunner([10, 11, 12], extras=("bf16",))
    cfg = TuningConfig()
    inp = [torch.zeros(8, 16)]

    exact_key = AutoTuner._get_cache_key(
        "spec_op", r2, ((8, 16),), cfg, ("bf16",)
    ).file_key

    # Within one table: exact file_key > exact rule > profile rule > op+runner wildcard.
    table = {
        "overrides": [
            {"op": "spec_op", "runner": "_RankedRunner", "tactic": 1},
            {
                "op": "spec_op",
                "runner": "_AltRunner",
                "profile": [[8, 16]],
                "tactic": 11,
            },
        ]
    }
    with autotune(False, tactic_overrides=table):
        # Shape-specific rule on r2 beats op-wide wildcard on r1.
        assert tuner.choose_one("spec_op", [r1, r2], cfg, inp) == (r2, 11)

        # Exact rule (with extras) beats shape-only rule; inner context beats outer.
        inner = {
            "overrides": [
                {
                    "op": "spec_op",
                    "runner": "_RankedRunner",
                    "profile": [[8, 16]],
                    "extras": "('bf16',)",
                    "tactic": 2,
                }
            ]
        }
        with autotune(False, tactic_overrides=inner):
            assert tuner.choose_one("spec_op", [r1, r2], cfg, inp) == (r1, 2)

        # Exact file_key beats everything in the same table.
        with_exact = {**table, exact_key: ["_AltRunner", 12]}
        with autotune(False, tactic_overrides=with_exact):
            assert tuner.choose_one("spec_op", [r1, r2], cfg, inp) == (r2, 12)
    assert profiled == []


def test_save_configs_roundtrip_as_tactic_overrides_with_compound_tactics(
    tuner_env, tmp_path
):
    tuner, profiled = tuner_env
    cublas_desc = (0, 1, 2, 3, 2**63 + 5, 6, 7, 2**64 - 1)
    cudnn_desc = (42, ((1, 0), (7, 3)))
    r1 = _RankedRunner([cublas_desc])
    r2 = _AltRunner([cudnn_desc])
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]

    cache_path = str(tmp_path / "saved.json")
    with autotune(True, cache=cache_path):
        winner = tuner.choose_one("compound_op", [r1], cfg, inp)
    assert winner == (r1, cublas_desc)

    tuner.clear_cache()
    profiled.clear()
    assert tuner.load_tactic_overrides(cache_path)
    assert tuner.may_select_runner_class("_RankedRunner")
    assert tuner._has_tune_data("compound_op")
    with autotune(True):
        assert tuner.choose_one("compound_op", [r1], cfg, inp) == (r1, cublas_desc)
    assert profiled == []

    # Also test compound cuDNN descriptor in declarative "overrides" JSON format.
    tuner.clear_tactic_overrides()
    decl_path = tmp_path / "cudnn_pin.json"
    decl_path.write_text(
        json.dumps(
            {
                "overrides": [
                    {
                        "op": "compound_op",
                        "runner": "_AltRunner",
                        "tactic": [42, [[1, 0], [7, 3]]],
                    }
                ]
            }
        )
    )
    with autotune(True, tactic_overrides=decl_path):
        assert tuner.choose_one("compound_op", [r1, r2], cfg, inp) == (r2, cudnn_desc)
    assert profiled == []


def test_override_invalid_and_blocklisted_safe_fallback(tuner_env, tmp_path):
    tuner, profiled = tuner_env
    r1 = _RankedRunner([0, 1, 2], valid_set={-1, 0, 1, 2})
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]

    # Invalid tactic rejected by validate_tactic -> safely falls back to tuning.
    bad_override = {
        "overrides": [{"op": "safe_op", "runner": "_RankedRunner", "tactic": 999}]
    }
    with autotune(True, tactic_overrides=bad_override):
        assert tuner.choose_one("safe_op", [r1], cfg, inp) == (r1, 0)
    assert len(profiled) == 3

    # Blocklisted tactic in override -> safely falls back to cached winner (0).
    bl_path = str(tmp_path / "blocklist.json")
    TacticsBlocklist.save(
        bl_path,
        {"safe_op::_RankedRunner": [2]},
        metadata={"gpu": "TestGPU", "flashinfer_version": "0.0.test"},
    )
    assert tuner._blocklist.load(bl_path)
    profiled.clear()
    blocked_override = {
        "overrides": [{"op": "safe_op", "runner": "_RankedRunner", "tactic": 2}]
    }
    with autotune(False, tactic_overrides=blocked_override):
        assert tuner.choose_one("safe_op", [r1], cfg, inp) == (r1, 0)
    assert profiled == []


def test_override_metadata_mismatch_and_schema_validation(tuner_env, tmp_path):
    tuner, _ = tuner_env

    # Mismatched _metadata -> returns False and ignores overrides safely.
    mismatch_path = tmp_path / "wrong_gpu.json"
    mismatch_path.write_text(
        json.dumps(
            {
                "_metadata": {"gpu": "OtherGPU"},
                "overrides": [{"op": "x", "runner": "_RankedRunner", "tactic": 1}],
            }
        )
    )
    assert tuner.load_tactic_overrides(mismatch_path) is False
    assert not tuner._has_active_tactic_overrides()

    # Wildcard _metadata matches.
    wildcard = {
        "_metadata": {"gpu": "*"},
        "overrides": [{"op": "x", "runner": "_RankedRunner", "tactic": 1}],
    }
    assert tuner.load_tactic_overrides(wildcard) is True
    assert tuner._has_active_tactic_overrides()
    tuner.clear_tactic_overrides()
    assert not tuner._has_active_tactic_overrides()

    # Schema validation errors.
    for bad_payload in [
        {"_metadata": "not_a_dict"},
        {"overrides": "not_a_list"},
        {"overrides": [{"op": "", "runner": "R", "tactic": 0}]},
        {"overrides": [{"op": "op", "runner": "R"}]},
        {"overrides": [{"op": "op", "runner": "R", "tactic": None}]},
        {"overrides": [{"op": "op", "runner": "R", "tactic": 0, "typo": 1}]},
        {"overrides": [{"op": "op", "runner": "R", "tactic": 0, "profile": []}]},
        {
            "overrides": [
                {"op": "op", "runner": "R", "tactic": 0, "profile": [[True, 8]]}
            ]
        },
        {
            "overrides": [
                {"op": "op", "runner": "R", "tactic": 0, "extras": "('bf16',)"}
            ]
        },
        {"('op', 'R', ((4, 8),), ())": ["R"]},
    ]:
        with pytest.raises(ValueError):
            tuner.load_tactic_overrides(bad_payload)

    with pytest.raises(TypeError):
        tuner.load_tactic_overrides(12345)  # type: ignore[arg-type]


def test_override_env_autoload_and_rank_tactics_and_replay_coverage(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
    fake_meta = lambda: {"gpu": "TestGPU", "flashinfer_version": "0.0.test"}
    monkeypatch.setattr("flashinfer.autotuner.autotuner._collect_metadata", fake_meta)
    monkeypatch.setattr("flashinfer.tactics_blocklist._collect_metadata", fake_meta)
    override_path = tmp_path / "env_overrides.json"
    override_path.write_text(
        json.dumps(
            {
                "overrides": [
                    {"op": "env_op", "runner": "_RankedRunner", "tactic": 2},
                ]
            }
        )
    )
    monkeypatch.setenv("FLASHINFER_TACTIC_OVERRIDES", str(override_path))
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    profiled = []
    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        lambda self, r, inputs, tactic, cfg, **kw: profiled.append(tactic) or 1.0,
    )

    runner = _RankedRunner([0, 1, 2])
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]

    # Env-loaded override works in rank_tactics(k > 1) without profiling.
    with autotune(True):
        assert tuner.rank_tactics("env_op", [runner], cfg, inp, k=2) == [2]
    assert profiled == []

    # Works with autotune_v2 ReplayCoverage + strict_replay=True.
    report = ReplayCoverage()
    with autotune_v2(
        mode="replay",
        cache_root=str(tmp_path / "v2_cache"),
        cache_scope="context",
        replay_report=report,
        strict_replay=True,
    ):
        assert tuner.choose_one("env_op", [runner], cfg, inp) == (runner, 2)
    assert report.hits == 1
    assert report.misses == 0
    assert report.records[0]["source"] == "override"
    assert report.records[0]["selected_tactic"] == "2"


def test_is_valid_cudnn_engine_knob_tactic():
    from flashinfer.gemm import gemm_base
    from flashinfer.gemm.gemm_base import _is_valid_cudnn_engine_knob_tactic

    assert _is_valid_cudnn_engine_knob_tactic((0, ()))
    assert not _is_valid_cudnn_engine_knob_tactic((-1, ()))
    assert not _is_valid_cudnn_engine_knob_tactic(-1)
    assert not _is_valid_cudnn_engine_knob_tactic(-1.0)
    assert not _is_valid_cudnn_engine_knob_tactic(3)
    assert not _is_valid_cudnn_engine_knob_tactic((True, ()))
    assert not _is_valid_cudnn_engine_knob_tactic((5, [(1, 0)]))
    assert not _is_valid_cudnn_engine_knob_tactic((5, ((1, True),)))
    assert not _is_valid_cudnn_engine_knob_tactic((5, ((1, 2, 3),)))
    if gemm_base.CUDNN_AVAILABLE:
        import cudnn

        valid_knob = int(next(iter(cudnn.knob_type.__members__.values())))
        assert _is_valid_cudnn_engine_knob_tactic((5, ((valid_knob, 0),)))
        assert not _is_valid_cudnn_engine_knob_tactic((5, ((999999, 0),)))
    else:
        assert _is_valid_cudnn_engine_knob_tactic((5, ((1, 0), (17, 4))))


def test_empty_runners_do_not_steal_candidate_budget(tuner_env):
    tuner, profiled = tuner_env
    active_1 = _RankedRunner(list(range(20)), ranked=list(range(20)))
    active_2 = _AltRunner(list(range(100, 120)), ranked=list(range(100, 120)))
    empty_runners = [_RankedRunner([]) for _ in range(6)]
    # 8 total runners, only 2 active -> budget=16 splits as 8 each (not 2!).
    with autotune(True, max_candidates=16):
        tuner.choose_one(
            "sparse_active_op",
            [active_1, active_2, *empty_runners],
            TuningConfig(),
            [torch.zeros(4, 8)],
        )
    assert sorted(t for r, t in profiled if r is active_1) == list(range(8))
    assert sorted(t for r, t in profiled if r is active_2) == list(range(100, 108))


def test_repeated_load_tactic_overrides_cross_runner_last_wins_and_source(
    tuner_env, tmp_path
):
    tuner, profiled = tuner_env
    r1 = _RankedRunner([0, 1, 2])
    r2 = _AltRunner([10, 11, 12])
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]

    f1 = tmp_path / "first.json"
    f2 = tmp_path / "second.json"
    f1.write_text(
        json.dumps(
            {
                "overrides": [
                    {"op": "multi_load_op", "runner": "_RankedRunner", "tactic": 1},
                    {"op": "only_first_op", "runner": "_RankedRunner", "tactic": 2},
                ]
            }
        )
    )
    f2.write_text(
        json.dumps(
            {
                "overrides": [
                    {"op": "multi_load_op", "runner": "_AltRunner", "tactic": 12},
                ]
            }
        )
    )
    assert tuner.load_tactic_overrides(f1)
    assert tuner.load_tactic_overrides(f2)

    # Second file pinned runners[1] (_AltRunner) and must beat first file's runners[0].
    assert tuner.choose_one("multi_load_op", [r1, r2], cfg, inp) == (r2, 12)
    # First file's entry for only_first_op keeps its own source attribution.
    assert tuner.choose_one("only_first_op", [r1, r2], cfg, inp) == (r1, 2)
    assert ("multi_load_op", "_AltRunner", str(f2)) in tuner._logged_override_hits
    assert ("only_first_op", "_RankedRunner", str(f1)) in tuner._logged_override_hits
    assert profiled == []


def test_json_to_tactic_nested_list_in_tuple_and_legacy_cudnn_override_skipped(
    tuner_env,
):
    from flashinfer.autotuner import _json_to_tactic

    assert _json_to_tactic((42, [[1, 0], [2, 3]])) == (42, ((1, 0), (2, 3)))

    tuner, profiled = tuner_env
    # Legacy cuDNN integer plan indices (>= 0) must be filtered out on load.
    legacy_payload = {
        "overrides": [
            {"op": "bf16_gemm", "runner": "CudnnBf16GemmRunner", "tactic": 3},
        ],
        "('fp8_gemm', 'CudnnFp8GemmRunner', ((1, 16, 64),), ())": [
            "CudnnFp8GemmRunner",
            0,
        ],
    }
    assert tuner.load_tactic_overrides(legacy_payload) is True
    assert not tuner._has_active_tactic_overrides()
    assert profiled == []


def test_autotune_v2_forwards_max_candidates_and_tactic_overrides(tuner_env):
    tuner, profiled = tuner_env
    runner = _RankedRunner(list(range(20)), ranked=list(range(19, -1, -1)))
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]

    with autotune_v2(
        mode="tune",
        persistent_cache=False,
        cache_scope="context",
        max_candidates=3,
    ):
        assert autotune_max_candidates() == 3
        tuner.choose_one("v2_budget_op", [runner], cfg, inp)
    # Top-3 ranked (19, 18, 17) plus v2's race_default (-1).
    assert sorted(t for _, t in profiled) == [-1, 17, 18, 19]

    profiled.clear()
    with autotune_v2(
        mode="tune",
        persistent_cache=False,
        cache_scope="context",
        tactic_overrides={
            "overrides": [
                {"op": "v2_pin_op", "runner": "_RankedRunner", "tactic": 5},
            ]
        },
    ):
        assert tuner.choose_one("v2_pin_op", [runner], cfg, inp) == (runner, 5)
    assert profiled == []
