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


def test_cudnn_tactic_validator_requires_canonical_unique_knobs(monkeypatch):
    from flashinfer.gemm import gemm_base, gemm_bf16_fp4_cudnn

    monkeypatch.setattr(gemm_base, "CUDNN_AVAILABLE", False)
    monkeypatch.setattr(gemm_bf16_fp4_cudnn, "CUDNN_AVAILABLE", False)

    # Canonical strictly-sorted unique knob IDs are valid.
    assert gemm_base._is_valid_cudnn_engine_knob_tactic((0, ()))
    assert gemm_base._is_valid_cudnn_engine_knob_tactic((3, ((1, 0), (5, 2))))
    assert gemm_base._is_valid_cudnn_engine_knob_tactic((3, ((1, 0), (2, 0), (10, 7))))

    # Unsorted knob pairs and duplicate knob IDs must be rejected so blocklist
    # identity (ordered tuple) and cuDNN plan dispatch always agree.
    assert not gemm_base._is_valid_cudnn_engine_knob_tactic((3, ((5, 2), (1, 0))))
    assert not gemm_base._is_valid_cudnn_engine_knob_tactic((3, ((1, 0), (1, 0))))
    assert not gemm_base._is_valid_cudnn_engine_knob_tactic((3, ((1, 0), (1, 2))))
    assert not gemm_base._is_valid_cudnn_engine_knob_tactic((-1, ()))
    assert not gemm_base._is_valid_cudnn_engine_knob_tactic((True, ()))

    # Every cuDNN engine+knob GEMM runner enforces the same canonical validator.
    # Bypass @lru_cache on cached factories so the mocked CUDNN_AVAILABLE=False
    # state neither reads from nor populates process-global runner caches.
    cfg = TuningConfig()
    cudnn_runners = [
        gemm_base._cudnn_gemm_fp8_runner.__wrapped__(),
        gemm_base._cudnn_gemm_bf16_runner.__wrapped__(),
        gemm_base._cudnn_mm_mxfp8_runner.__wrapped__(),
        gemm_base._cudnn_gemm_fp4_runner.__wrapped__(cfg),
        gemm_base._cudnn_gemm_mxfp8_runner(),
        gemm_bf16_fp4_cudnn._cudnn_bf16_fp4_runner(cfg),
    ]
    for runner in cudnn_runners:
        assert runner.validate_tactic([], -1)
        assert runner.validate_tactic([], (3, ((1, 0), (5, 2))))
        assert not runner.validate_tactic([], (3, ((5, 2), (1, 0))))
        assert not runner.validate_tactic([], (3, ((1, 0), (1, 2))))
        assert not runner.validate_tactic([], (-1, ()))
        assert not runner.validate_tactic([], -1.0)


def test_legacy_exact_key_override_uses_validate_cached_tactic(tuner_env, tmp_path):
    tuner, profiled = tuner_env
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]

    class _LegacyMoeRunner(TunableRunner):
        def __init__(self, *, allow_cached: bool = True):
            self._allow_cached = allow_cached
            self.validate_tactic_calls = 0
            self.validate_cached_calls = 0

        def get_cache_key_extras(self, inputs):
            return ("base", True, (10, 0))

        def legacy_cache_key_extras(self, inputs):
            return (("base",),)

        def validate_tactic(self, inputs, tactic):
            self.validate_tactic_calls += 1
            return True

        def validate_cached_tactic(self, inputs, tactic):
            self.validate_cached_calls += 1
            return self._allow_cached and tactic in (1, 2)

        def get_valid_tactics(self, inputs, profile):
            return [0, 1, 2]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    class _LegacyWithoutCachedValidator(TunableRunner):
        def get_cache_key_extras(self, inputs):
            return ("base", True, (10, 0))

        def legacy_cache_key_extras(self, inputs):
            return (("base",),)

        def validate_tactic(self, inputs, tactic):
            return True

        def get_valid_tactics(self, inputs, profile):
            return [0, 1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    runner = _LegacyMoeRunner(allow_cached=True)
    current_key = AutoTuner._get_cache_key(
        "legacy_moe_op", runner, ((4, 8),), cfg, runner.get_cache_key_extras(inp)
    )
    legacy_key = AutoTuner._get_cache_key(
        "legacy_moe_op", runner, ((4, 8),), cfg, ("base",)
    )
    assert current_key.file_key != legacy_key.file_key

    legacy_file = tmp_path / "legacy_override.json"
    legacy_file.write_text(
        json.dumps({legacy_key.file_key: ["_LegacyMoeRunner", 2]}),
        encoding="utf-8",
    )

    # Exact-key override containing only the legacy alias matches in both
    # replay and tuning modes and validates via validate_cached_tactic.
    with autotune(False, tactic_overrides=str(legacy_file)):
        assert tuner.choose_one("legacy_moe_op", [runner], cfg, inp) == (runner, 2)
    assert runner.validate_cached_calls == 1
    assert runner.validate_tactic_calls == 0

    with autotune(True, tactic_overrides=str(legacy_file)):
        assert tuner.choose_one("legacy_moe_op", [runner], cfg, inp) == (runner, 2)
    assert profiled == []
    assert runner.validate_cached_calls == 3  # profile check + final selection

    # Geometry rejection in validate_cached_tactic must reject the legacy alias
    # even when validate_tactic returns True unconditionally.
    rejecting_runner = _LegacyMoeRunner(allow_cached=False)
    with autotune(False, tactic_overrides=str(legacy_file)):
        assert tuner.choose_one("legacy_moe_op", [rejecting_runner], cfg, inp) == (
            rejecting_runner,
            -1,
        )
    assert rejecting_runner.validate_cached_calls == 1
    assert rejecting_runner.validate_tactic_calls == 0

    # Runners without validate_cached_tactic must reject legacy alias overrides.
    no_cached_validator = _LegacyWithoutCachedValidator()
    legacy_no_val_key = AutoTuner._get_cache_key(
        "legacy_moe_op", no_cached_validator, ((4, 8),), cfg, ("base",)
    )
    no_val_file = tmp_path / "legacy_no_val.json"
    no_val_file.write_text(
        json.dumps({legacy_no_val_key.file_key: ["_LegacyWithoutCachedValidator", 1]}),
        encoding="utf-8",
    )
    with autotune(False, tactic_overrides=str(no_val_file)):
        assert tuner.choose_one("legacy_moe_op", [no_cached_validator], cfg, inp) == (
            no_cached_validator,
            -1,
        )

    # When both current and legacy exact keys exist in the same override table,
    # the current key takes precedence and validates via validate_tactic.
    both_file = tmp_path / "both_keys.json"
    both_file.write_text(
        json.dumps(
            {
                legacy_key.file_key: ["_LegacyMoeRunner", 2],
                current_key.file_key: ["_LegacyMoeRunner", 1],
            }
        ),
        encoding="utf-8",
    )
    runner_both = _LegacyMoeRunner(allow_cached=True)
    with autotune(False, tactic_overrides=str(both_file)):
        assert tuner.choose_one("legacy_moe_op", [runner_both], cfg, inp) == (
            runner_both,
            1,
        )
    assert runner_both.validate_tactic_calls == 1
    assert runner_both.validate_cached_calls == 0


def test_nested_compound_stage_override_rejected_without_polluting_parent(tuner_env):
    tuner, profiled = tuner_env
    inner = _RankedRunner([0, 1, 2])
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]

    class _CompoundRunner(TunableRunner):
        def __init__(self, k: int = 2):
            self._k = k

        def get_valid_tactics(self, inputs, profile):
            g1 = tuner.rank_tactics("stage_gemm1", [inner], cfg, inputs, k=self._k)
            return [(t, 0) for t in g1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    parent = _CompoundRunner(k=2)
    parent_k1 = _CompoundRunner(k=1)
    stage_pin = {
        "overrides": [
            {"op": "stage_gemm1", "runner": "_RankedRunner", "tactic": 2},
        ]
    }

    # Nested stage pin inside compound choose_one or outer rank_tactics(k>1)
    # must be rejected cleanly for both rank_tactics(k>1) and rank_tactics(k=1)
    # delegation, without polluting profiling_cache or ranked_cache.
    for runner_under_test in (parent, parent_k1):
        with (
            pytest.raises(ValueError, match="stage_gemm1.*compound_op"),
            autotune(True, tactic_overrides=stage_pin),
        ):
            tuner.choose_one("compound_op", [runner_under_test], cfg, inp)
        assert len(tuner.profiling_cache) == 0
        assert len(tuner._ranked_cache()) == 0
        assert profiled == []

        with (
            pytest.raises(ValueError, match="stage_gemm1.*compound_op"),
            autotune(True, tactic_overrides=stage_pin),
        ):
            tuner.rank_tactics("compound_op", [runner_under_test], cfg, inp, k=2)
        assert len(tuner.profiling_cache) == 0
        assert len(tuner._ranked_cache()) == 0
        assert profiled == []

    # Standalone (non-nested) rank_tactics still honors the override cleanly.
    with autotune(True, tactic_overrides=stage_pin):
        assert tuner.rank_tactics("stage_gemm1", [inner], cfg, inp, k=2) == [2]
        assert tuner.rank_tactics("stage_gemm1", [inner], cfg, inp, k=1) == [2]
    assert profiled == []

    # Pinning the outer compound op and its compound tactic directly works cleanly
    # for both choose_one and rank_tactics(k>1).
    outer_pin = {
        "overrides": [
            {"op": "compound_op", "runner": "_CompoundRunner", "tactic": [2, 0]},
        ]
    }
    with autotune(True, tactic_overrides=outer_pin):
        assert tuner.choose_one("compound_op", [parent], cfg, inp) == (parent, (2, 0))
        assert tuner.rank_tactics("compound_op", [parent], cfg, inp, k=2) == [(2, 0)]
    assert len(tuner.profiling_cache) == 0
    assert len(tuner._ranked_cache()) == 0
    assert profiled == []


def test_mla_cake_memo_state_bypasses_scoped_tactic_overrides(tuner_env):
    from flashinfer.mla import _core as mla_core

    tuner, _ = tuner_env
    base_state = mla_core._mla_cake_memo_state(tuner)
    assert base_state is not None

    pin = {
        "overrides": [
            {
                "op": "trtllm_batch_decode_mla",
                "runner": "CakeMlaDecodeRunner",
                "tactic": 0,
            }
        ]
    }
    with autotune(False, tactic_overrides=pin):
        assert mla_core._mla_cake_memo_state(tuner) is None
    assert mla_core._mla_cake_memo_state(tuner) == base_state

    # Global load/clear advances winner-source generation so memo state changes.
    assert tuner.load_tactic_overrides(pin) is True
    loaded_state = mla_core._mla_cake_memo_state(tuner)
    assert loaded_state is not None
    assert loaded_state != base_state
    tuner.clear_tactic_overrides()
    cleared_state = mla_core._mla_cake_memo_state(tuner)
    assert cleared_state is not None
    assert cleared_state != loaded_state


def test_two_stage_gemm2_pin_preserves_gemm1_shortlist_and_winner(tuner_env):
    tuner, profiled = tuner_env
    inner = _RankedRunner([0, 1, 2])
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]

    class _TwoStageCompoundRunner(TunableRunner):
        def __init__(self, k1: int = 2):
            self._k1 = k1

        def get_valid_tactics(self, inputs, profile):
            g1 = tuner.rank_tactics("two_stage_gemm1", [inner], cfg, inputs, k=self._k1)
            g2 = tuner.rank_tactics("two_stage_gemm2", [inner], cfg, inputs, k=2)
            return [(a, b) for a in g1 for b in g2]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    for k1 in (2, 1):
        tuner.clear_cache()
        parent = _TwoStageCompoundRunner(k1=k1)
        with autotune(True, max_candidates=16):
            assert (
                tuner.choose_one("two_stage_compound", [parent], cfg, inp)[0] is parent
            )
        profiled.clear()

        # Retrying with max_candidates=0 and a GEMM2-only pin must NOT replace
        # GEMM1's cached shortlist or winner when GEMM2 rejects the pin.
        gemm2_pin = {
            "overrides": [
                {"op": "two_stage_gemm2", "runner": "_RankedRunner", "tactic": 2}
            ]
        }
        with (
            pytest.raises(ValueError, match="two_stage_gemm2.*two_stage_compound"),
            autotune(True, max_candidates=0, tactic_overrides=gemm2_pin),
        ):
            tuner.choose_one("two_stage_compound", [parent], cfg, inp)

        # Check GEMM1's cached winner independently via lookup-only first, then
        # verify prior shortlist and parent winner still hit without profiling.
        profiled.clear()
        with autotune(False):
            assert tuner.choose_one("two_stage_gemm1", [inner], cfg, inp) == (inner, 0)
        with autotune(True, max_candidates=16):
            tuner.rank_tactics("two_stage_gemm1", [inner], cfg, inp, k=k1)
            tuner.choose_one("two_stage_compound", [parent], cfg, inp)
        assert profiled == []


def test_multibucket_later_profile_stage_pin_preserves_earlier_bucket(tuner_env):
    tuner, profiled = tuner_env
    inner = _RankedRunner([0, 1, 2])
    stage_cfg = TuningConfig()
    parent_cfg = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(4, 8),
                map_to_tuning_buckets=make_bucket_mapper((4, 8)),
            ),
        )
    )

    class _DynamicTwoStageRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            g1 = tuner.rank_tactics("mb_gemm1", [inner], stage_cfg, inputs, k=2)
            g2 = tuner.rank_tactics("mb_gemm2", [inner], stage_cfg, inputs, k=2)
            return [(a, b) for a in g1 for b in g2]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    parent = _DynamicTwoStageRunner()
    inp4 = [torch.zeros(4, 8)]

    with autotune(True, max_candidates=16):
        assert tuner.choose_one("mb_compound", [parent], parent_cfg, inp4)[0] is parent

    # Pin GEMM2 ONLY on the second bucket [[8, 8]]. When bucket 2 rejects the
    # pin, bucket 1's prior capped GEMM1 shortlist/winner and parent winner
    # must stay completely intact.
    gemm2_bucket8_pin = {
        "overrides": [
            {
                "op": "mb_gemm2",
                "runner": "_RankedRunner",
                "profile": [[8, 8]],
                "tactic": 2,
            }
        ]
    }
    with (
        pytest.raises(ValueError, match="mb_gemm2.*mb_compound"),
        autotune(True, max_candidates=0, tactic_overrides=gemm2_bucket8_pin),
    ):
        tuner.choose_one("mb_compound", [parent], parent_cfg, inp4)

    profiled.clear()
    with autotune(False):
        assert tuner.choose_one("mb_gemm1", [inner], stage_cfg, inp4) == (inner, 0)
    with autotune(True, max_candidates=16):
        assert tuner.rank_tactics("mb_gemm1", [inner], stage_cfg, inp4, k=2) == [0, 1]
        assert tuner.choose_one("mb_compound", [parent], parent_cfg, inp4)[0] is parent
    assert profiled == []


def test_deferred_stage_winner_validates_against_actual_inputs(tuner_env):
    tuner, _ = tuner_env
    stage_cfg = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(8,),
                map_to_tuning_buckets=lambda x: 8,
            ),
        )
    )
    parent_cfg = TuningConfig()

    class _RowEightOnlyRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [0]

        def validate_tactic(self, inputs, tactic):
            return tactic == -1 or (inputs is not None and inputs[0].shape[0] == 8)

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    inner = _RowEightOnlyRunner()
    observed_stage: list[list[int]] = []

    class _ParentK1Runner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            g1 = tuner.rank_tactics("val_stage_k1", [inner], stage_cfg, inputs, k=1)
            observed_stage.append(list(g1))
            return [(t, 0) for t in g1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    parent = _ParentK1Runner()
    unrelated_pin = {
        "overrides": [{"op": "other_op", "runner": "_RankedRunner", "tactic": 0}]
    }
    inp7 = [torch.zeros(7, 8)]
    with autotune(True, tactic_overrides=unrelated_pin):
        tuner.choose_one("val_compound_k1", [parent], parent_cfg, inp7)
    # Tactic 0 won on synthesized bucket (8, 8) but fails validate_tactic on
    # actual inputs (7, 8), so nested k=1 stage must reject it -> fallback [-1].
    assert observed_stage == [[-1]]


def test_deferred_stage_commit_preserves_stage_time_policy(tuner_env):
    tuner, profiled = tuner_env
    inner = _RankedRunner([0, 1, 2], ranked=[0, 1, 2])
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]

    class _InnerCappedCompoundRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            with autotune(True, max_candidates=1):
                g1 = tuner.rank_tactics("pol_stage_gemm1", [inner], cfg, inputs, k=2)
            return [(t, 0) for t in g1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    parent = _InnerCappedCompoundRunner()
    unrelated_pin = {
        "overrides": [{"op": "other_op", "runner": "_RankedRunner", "tactic": 0}]
    }
    with autotune(True, max_candidates=0, tactic_overrides=unrelated_pin):
        tuner.choose_one("pol_compound", [parent], cfg, inp)

    # The inner stage was measured under max_candidates=1 (shortlist policy),
    # NOT the outer max_candidates=0 (full policy), so a later full-search
    # choose_one must re-tune all 3 tactics instead of reusing the capped entry.
    profiled.clear()
    with autotune(True, max_candidates=0):
        tuner.choose_one("pol_stage_gemm1", [inner], cfg, inp)
    assert len(profiled) == 3


def test_deferred_stage_commits_preserve_stage_cache_identity(
    tuner_env, monkeypatch, tmp_path
):
    """Deferred child commits must write to the child's cache partition/store,
    never leaking persistent_cache=False or scoped-store winners into an ambient store.
    """
    from flashinfer.autotune_cache import autotune_v2, autotune_v2_reload

    tuner, _ = tuner_env
    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        lambda self, r, inputs, tactic, cfg, **kw: (
            1.0 if tactic in (0, (0, 0)) else 2.0
        ),
    )

    inner = _RankedRunner([0, 1])
    cfg = TuningConfig(use_cold_l2_cache=False)
    inp = [torch.zeros(4, 8)]
    ambient_root = tmp_path / "ambient_store"
    scoped_root = tmp_path / "scoped_store"

    # Attach an ambient managed store (cache_scope="process").
    with autotune_v2(mode="replay", cache_root=str(ambient_root)):
        pass
    assert tuner._managed_cache is not None

    class _MixedScopeCompoundRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            with autotune_v2(persistent_cache=False):
                ranked = tuner.rank_tactics("child_mem_rank", [inner], cfg, inputs, k=2)
                _, chosen = tuner.choose_one("child_mem_choose", [inner], cfg, inputs)
            with autotune_v2(cache_root=str(scoped_root), cache_scope="context"):
                tuner.choose_one("child_scoped_choose", [inner], cfg, inputs)
            return [(t, chosen) for t in ranked]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    parent = _MixedScopeCompoundRunner()
    unrelated_pin = {
        "overrides": [{"op": "other_op", "runner": "_RankedRunner", "tactic": 1}]
    }
    # Outer v1 autotune() activates staging while the ambient store is active.
    with autotune(True, tactic_overrides=unrelated_pin):
        assert tuner.choose_one("outer_ambient_op", [parent], cfg, inp) == (
            parent,
            (0, 0),
        )

    # The memory-only children must live in the memory-only partition, NOT the
    # ambient store, and the scoped child must live only in scoped_root.
    with autotune_v2(mode="replay", persistent_cache=False):
        assert tuner.choose_one("child_mem_rank", [inner], cfg, inp) == (inner, 0)
        assert tuner.choose_one("child_mem_choose", [inner], cfg, inp) == (inner, 0)

    autotune_v2_reload()
    with autotune_v2(mode="replay", cache_root=str(ambient_root)):
        assert tuner.choose_one("outer_ambient_op", [parent], cfg, inp) == (
            parent,
            (0, 0),
        )
        assert tuner.choose_one("child_mem_rank", [inner], cfg, inp) == (inner, -1)
        assert tuner.choose_one("child_mem_choose", [inner], cfg, inp) == (inner, -1)
        assert tuner.choose_one("child_scoped_choose", [inner], cfg, inp) == (inner, -1)

    with autotune_v2(mode="replay", cache_root=str(scoped_root), cache_scope="context"):
        assert tuner.choose_one("child_scoped_choose", [inner], cfg, inp) == (inner, 0)


class _DistOomRunner(TunableRunner):
    def __init__(self, oom_stage: str | None = None):
        self.oom_stage = oom_stage

    def get_valid_tactics(self, inputs, profile):
        if self.oom_stage == "candidates":
            raise MemoryError("simulated candidate OOM")
        return [0, 1, 2]

    def rank_tactics_heuristic(self, inputs, profile, tactics):
        if self.oom_stage == "budget":
            raise MemoryError("simulated budget OOM")
        return tactics

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        if do_preparation and self.oom_stage == "prepare":
            raise MemoryError("simulated runner preparation OOM")
        return inputs[0]


class _DistFailingIdentityRunner(TunableRunner):
    def __init__(self, fail_identity: bool = False):
        self._fail_identity = fail_identity

    def get_valid_tactics(self, inputs, profile):
        return [0, 1]

    def get_tactic_identity(self, inputs, tactic):
        if self._fail_identity:
            raise RuntimeError("simulated identity lookup failure")
        return tactic

    def forward(self, inputs, tactic=-1, **kwargs):
        return inputs[0]


def _dist_oom_retire_and_identity_error_worker(
    rank: int, world: int, init_method: str, root_str: str
):
    import datetime
    import os
    from pathlib import Path
    import torch.distributed as dist

    from flashinfer.autotune_cache import autotune_v2, autotune_v2_reload
    from flashinfer.autotuner import set_autotune_process_group
    from flashinfer.autotuner.autotuner import _TuningGroupError

    os.environ["FLASHINFER_AUTOTUNER_LOAD_FROM_FILE"] = "0"
    root = Path(root_str)
    torch.cuda.is_current_stream_capturing = lambda: False

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        # Seed divergent winners per rank when tuning locally without a group.
        preferred = 0 if rank == 0 else 1
        return 1.0 if tactic == preferred else 2.0

    AutoTuner._profile_single_kernel = profile
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        tuner = AutoTuner.get()
        tuner.clear_cache()
        cfg = TuningConfig(use_cold_l2_cache=False)
        inp = [torch.zeros(4, 8)]
        rank_cache = root / f"rank{rank}_cache"
        oom_cases = [
            ("oom_cand_op", "candidates"),
            ("oom_budget_op", "budget"),
            ("oom_prep_op", "prepare"),
        ]

        # 1. Seed each rank's separate managed store with a different cached winner.
        seed_runner = _DistOomRunner(oom_stage=None)
        with autotune_v2(cache_root=rank_cache, max_candidates=2):
            for op_name, _ in oom_cases:
                assert tuner.choose_one(op_name, [seed_runner], cfg, inp) == (
                    seed_runner,
                    0 if rank == 0 else 1,
                )
        dist.barrier()

        # 2. Enter distributed tuning with an unrelated override (activating
        #    stage commits) and trigger rank-1 MemoryError in each prep phase.
        set_autotune_process_group(dist.group.WORLD)
        unrelated_pin = {
            "overrides": [
                {"op": "unrelated_op", "runner": "_DistOomRunner", "tactic": 0}
            ]
        }
        for op_name, stage in oom_cases:
            runner = _DistOomRunner(oom_stage=stage if rank == 1 else None)
            with autotune_v2(
                cache_root=rank_cache, max_candidates=2, tactic_overrides=unrelated_pin
            ):
                assert tuner.choose_one(op_name, [runner], cfg, inp) == (runner, -1)

        # 3. After clearing the group and reloading stores, the group-rejected
        #    winners must stay retired and never replay.
        dist.barrier()
        set_autotune_process_group(None)
        autotune_v2_reload()
        replay_runner = _DistOomRunner(oom_stage=None)
        with autotune_v2(mode="replay", cache_root=rank_cache):
            for op_name, _ in oom_cases:
                assert tuner.choose_one(op_name, [replay_runner], cfg, inp) == (
                    replay_runner,
                    -1,
                )

        # 4. In rank_tactics, a rank-local get_tactic_identity failure on an
        #    override must report via plan_error so peers fail cleanly instead of hanging.
        dist.barrier()
        set_autotune_process_group(dist.group.WORLD)
        id_runner = _DistFailingIdentityRunner(fail_identity=(rank == 1))
        id_override = {
            "overrides": [
                {
                    "op": "dist_bad_id_rank_op",
                    "runner": "_DistFailingIdentityRunner",
                    "tactic": 1,
                }
            ]
        }
        failed = False
        try:
            with autotune_v2(cache_root=rank_cache, tactic_overrides=id_override):
                tuner.rank_tactics("dist_bad_id_rank_op", [id_runner], cfg, inp, k=2)
        except _TuningGroupError:
            failed = True
        assert failed, (
            f"rank {rank}: expected _TuningGroupError on override identity failure"
        )
        dist.barrier()
    finally:
        set_autotune_process_group(None)
        dist.destroy_process_group()


class _DistSimpleRunner(TunableRunner):
    def get_valid_tactics(self, inputs, profile):
        return [0, 1]

    def forward(self, inputs, tactic=-1, **kwargs):
        return inputs[0]


class _DistCompoundRunner(TunableRunner):
    def __init__(self, inner: TunableRunner, cfg: TuningConfig):
        self._inner = inner
        self._cfg = cfg

    def get_valid_tactics(self, inputs, profile):
        tuner = AutoTuner.get()
        g1 = tuner.rank_tactics(
            "dist_stage_gemm1", [self._inner], self._cfg, inputs, k=2
        )
        g2 = tuner.rank_tactics(
            "dist_stage_gemm2", [self._inner], self._cfg, inputs, k=2
        )
        return [(a, b) for a in g1 for b in g2]

    def forward(self, inputs, tactic=-1, **kwargs):
        return inputs[0]


def _dist_override_worker(rank: int, world: int, init_method: str, root_str: str):
    import datetime
    import os
    from pathlib import Path
    import torch.distributed as dist

    from flashinfer.autotune_cache import autotune_v2, autotune_v2_reload
    from flashinfer.autotuner import set_autotune_process_group
    from flashinfer.autotuner.autotuner import _TuningGroupError

    os.environ["FLASHINFER_AUTOTUNER_LOAD_FROM_FILE"] = "0"
    root = Path(root_str)
    torch.cuda.is_current_stream_capturing = lambda: False
    calls: list[object] = []

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        calls.append(tactic)
        score = 1.0 if tactic in (0, (0, 0)) else 2.0
        elapsed = torch.tensor([score], dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        return elapsed.item()

    AutoTuner._profile_single_kernel = profile
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        tuner = AutoTuner.get()
        tuner.clear_cache()
        runner = _DistSimpleRunner()
        cfg = TuningConfig(use_cold_l2_cache=False)
        inp = [torch.zeros(4, 8)]
        cache_root = root / "v2_cache"

        # 1. Establish valid shared winners and shortlist across both ranks.
        set_autotune_process_group(dist.group.WORLD)
        with autotune_v2(cache_root=cache_root):
            assert tuner.choose_one("dist_override_op", [runner], cfg, inp) == (
                runner,
                0,
            )
            assert tuner.rank_tactics(
                "dist_override_rank_op", [runner], cfg, inp, k=2
            ) == [0, 1]
        dist.barrier()

        # 2. Rank-local override disagreement on choose_one must fail with
        #    _TuningGroupError BEFORE profiling or retiring the valid shared cache.
        calls.clear()
        rank0_override = (
            {
                "overrides": [
                    {
                        "op": "dist_override_op",
                        "runner": "_DistSimpleRunner",
                        "tactic": 1,
                    }
                ]
            }
            if rank == 0
            else None
        )
        failed = False
        try:
            with autotune_v2(cache_root=cache_root, tactic_overrides=rank0_override):
                tuner.choose_one("dist_override_op", [runner], cfg, inp)
        except _TuningGroupError:
            failed = True
        assert failed, (
            f"rank {rank}: expected _TuningGroupError on choose_one override mismatch"
        )
        assert calls == [], (
            f"rank {rank}: unexpected profiling on override mismatch: {calls}"
        )

        # 3. Rank-local override disagreement on rank_tactics must preserve the
        #    cached shortlist (checked both immediately and after reload).
        rank0_rank_override = (
            {
                "overrides": [
                    {
                        "op": "dist_override_rank_op",
                        "runner": "_DistSimpleRunner",
                        "tactic": 1,
                    }
                ]
            }
            if rank == 0
            else None
        )
        failed_rank = False
        try:
            with autotune_v2(
                cache_root=cache_root, tactic_overrides=rank0_rank_override
            ):
                tuner.rank_tactics("dist_override_rank_op", [runner], cfg, inp, k=2)
        except _TuningGroupError:
            failed_rank = True
        assert failed_rank, (
            f"rank {rank}: expected _TuningGroupError on rank_tactics override mismatch"
        )
        assert calls == [], (
            f"rank {rank}: unexpected profiling on rank_tactics mismatch: {calls}"
        )

        # The retained shortlist must serve the unpinned lookup without profiling.
        with autotune_v2(cache_root=cache_root):
            assert tuner.rank_tactics(
                "dist_override_rank_op", [runner], cfg, inp, k=2
            ) == [0, 1]
        assert calls == [], (
            f"rank {rank}: shortlist was not retained after mismatch: {calls}"
        )

        # 4. Prior valid shared cache entries must remain intact after reload.
        dist.barrier()
        set_autotune_process_group(None)
        autotune_v2_reload()
        with autotune_v2(mode="replay", cache_root=cache_root):
            assert tuner.choose_one("dist_override_op", [runner], cfg, inp) == (
                runner,
                0,
            )
            assert tuner.choose_one("dist_override_rank_op", [runner], cfg, inp) == (
                runner,
                0,
            )

        # 5. Identical overrides on all ranks agree cleanly with 0 profiling and
        #    leave the underlying managed cache untouched.
        dist.barrier()
        set_autotune_process_group(dist.group.WORLD)
        shared_override = {
            "overrides": [
                {"op": "dist_override_op", "runner": "_DistSimpleRunner", "tactic": 1}
            ]
        }
        calls.clear()
        with autotune_v2(cache_root=cache_root, tactic_overrides=shared_override):
            assert tuner.choose_one("dist_override_op", [runner], cfg, inp) == (
                runner,
                1,
            )
        assert calls == []
        set_autotune_process_group(None)
        with autotune_v2(mode="replay", cache_root=cache_root):
            assert tuner.choose_one("dist_override_op", [runner], cfg, inp) == (
                runner,
                0,
            )
        dist.barrier()
    finally:
        set_autotune_process_group(None)
        dist.destroy_process_group()


def _dist_compound_stage_pin_worker(
    rank: int, world: int, init_method: str, root_str: str
):
    import datetime
    import os
    from pathlib import Path
    import torch.distributed as dist

    from flashinfer.autotune_cache import autotune_v2, autotune_v2_reload
    from flashinfer.autotuner import set_autotune_process_group
    from flashinfer.autotuner.autotuner import _TuningGroupError

    os.environ["FLASHINFER_AUTOTUNER_LOAD_FROM_FILE"] = "0"
    root = Path(root_str)
    torch.cuda.is_current_stream_capturing = lambda: False
    calls: list[object] = []

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        calls.append(tactic)
        scores = {0: 1.0, 1: 2.0, (0, 0): 1.0, (0, 1): 2.0, (1, 0): 3.0, (1, 1): 4.0}
        score = scores.get(tactic, 5.0)
        elapsed = torch.tensor([score], dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        return elapsed.item()

    AutoTuner._profile_single_kernel = profile
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        tuner = AutoTuner.get()
        tuner.clear_cache()
        inner = _DistSimpleRunner()
        cfg = TuningConfig(use_cold_l2_cache=False)
        parent = _DistCompoundRunner(inner, cfg)
        inp = [torch.zeros(4, 8)]
        cache_root = root / "v2_compound_cache"

        # 1. Warm the managed winner & shortlists under an explicit capped policy
        #    so the test does not depend on FLASHINFER_AUTOTUNE_MAX_CANDIDATES.
        set_autotune_process_group(dist.group.WORLD)
        with autotune_v2(cache_root=cache_root, max_candidates=16):
            assert tuner.choose_one("dist_compound_op", [parent], cfg, inp) == (
                parent,
                (0, 0),
            )
            assert tuner.rank_tactics(
                "dist_compound_rank_op", [parent], cfg, inp, k=2
            ) == [(0, 0), (0, 1)]
        dist.barrier()

        # 2. A distributed full-search retry (max_candidates=0) with a rejected
        #    GEMM2-only stage pin must fail cleanly WITHOUT retiring or replacing
        #    GEMM1's cached stage shortlist/winner OR the parent's winner/shortlist.
        stage_pin = {
            "overrides": [
                {
                    "op": "dist_stage_gemm2",
                    "runner": "_DistSimpleRunner",
                    "tactic": 1,
                }
            ]
        }
        failed_choose = False
        try:
            with autotune_v2(
                cache_root=cache_root, max_candidates=0, tactic_overrides=stage_pin
            ):
                tuner.choose_one("dist_compound_op", [parent], cfg, inp)
        except _TuningGroupError:
            failed_choose = True
        assert failed_choose, (
            f"rank {rank}: expected _TuningGroupError for nested stage pin in choose_one"
        )

        failed_rank = False
        try:
            with autotune_v2(
                cache_root=cache_root, max_candidates=0, tactic_overrides=stage_pin
            ):
                tuner.rank_tactics("dist_compound_rank_op", [parent], cfg, inp, k=2)
        except _TuningGroupError:
            failed_rank = True
        assert failed_rank, (
            f"rank {rank}: expected _TuningGroupError for nested stage pin in rank_tactics"
        )

        # 3. Prior capped-policy stage and parent shortlists/winners must survive
        #    both immediately (0 profiling) and after reload.
        calls.clear()
        with autotune_v2(cache_root=cache_root, max_candidates=16):
            assert tuner.rank_tactics("dist_stage_gemm1", [inner], cfg, inp, k=2) == [
                0,
                1,
            ]
            assert tuner.rank_tactics("dist_stage_gemm2", [inner], cfg, inp, k=2) == [
                0,
                1,
            ]
            assert tuner.rank_tactics(
                "dist_compound_rank_op", [parent], cfg, inp, k=2
            ) == [(0, 0), (0, 1)]
        assert calls == [], (
            f"rank {rank}: stage or parent shortlist was not retained: {calls}"
        )

        dist.barrier()
        set_autotune_process_group(None)
        autotune_v2_reload()
        with autotune_v2(mode="replay", cache_root=cache_root):
            assert tuner.choose_one("dist_stage_gemm1", [inner], cfg, inp) == (inner, 0)
            assert tuner.choose_one("dist_stage_gemm2", [inner], cfg, inp) == (inner, 0)
            assert tuner.choose_one("dist_compound_op", [parent], cfg, inp) == (
                parent,
                (0, 0),
            )
            assert tuner.choose_one("dist_compound_rank_op", [parent], cfg, inp) == (
                parent,
                (0, 0),
            )

        # 4. An unrelated override must still allow staged stage commits to flush
        #    cleanly on full-search success.
        dist.barrier()
        set_autotune_process_group(dist.group.WORLD)
        unrelated_pin = {
            "overrides": [
                {"op": "unrelated_op", "runner": "_DistSimpleRunner", "tactic": 1}
            ]
        }
        with autotune_v2(
            cache_root=cache_root, max_candidates=0, tactic_overrides=unrelated_pin
        ):
            assert tuner.choose_one("dist_compound_op", [parent], cfg, inp) == (
                parent,
                (0, 0),
            )
        calls.clear()
        with autotune_v2(cache_root=cache_root, max_candidates=0):
            assert tuner.rank_tactics("dist_stage_gemm1", [inner], cfg, inp, k=2) == [
                0,
                1,
            ]
            assert tuner.rank_tactics("dist_stage_gemm2", [inner], cfg, inp, k=2) == [
                0,
                1,
            ]
            assert tuner.choose_one("dist_compound_op", [parent], cfg, inp) == (
                parent,
                (0, 0),
            )
        assert calls == [], (
            f"rank {rank}: staged commits did not flush after success: {calls}"
        )
        dist.barrier()
    finally:
        set_autotune_process_group(None)
        dist.destroy_process_group()


def test_distributed_override_disagreement_preserves_shared_cache(tmp_path):
    from tests.comm.test_helpers.distributed import file_rendezvous, run_processes

    with file_rendezvous() as init_method:
        run_processes(
            _dist_override_worker,
            [(rank, 2, init_method, str(tmp_path)) for rank in range(2)],
            timeout=120,
        )


def test_distributed_rejected_stage_pin_preserves_shared_winner(tmp_path):
    from tests.comm.test_helpers.distributed import file_rendezvous, run_processes

    with file_rendezvous() as init_method:
        run_processes(
            _dist_compound_stage_pin_worker,
            [(rank, 2, init_method, str(tmp_path)) for rank in range(2)],
            timeout=120,
        )


def test_distributed_oom_retirement_and_rank_override_identity_error(tmp_path):
    from tests.comm.test_helpers.distributed import file_rendezvous, run_processes

    with file_rendezvous() as init_method:
        run_processes(
            _dist_oom_retire_and_identity_error_worker,
            [(rank, 2, init_method, str(tmp_path)) for rank in range(2)],
            timeout=120,
        )
