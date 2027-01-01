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
from flashinfer.autotuner import autotuner as autotuner_mod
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


def test_override_specificity_and_innermost_table_precedence(
    tuner_env, monkeypatch, tmp_path
):
    """Within one table: descending specificity. Across tables: innermost wins first."""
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

        # Exact file_key beats everything in the same table.
        with_exact = {**table, exact_key: ["_AltRunner", 12]}
        with autotune(False, tactic_overrides=with_exact):
            assert tuner.choose_one("spec_op", [r1, r2], cfg, inp) == (r2, 12)

            # Across tables: innermost table wins BEFORE ordering by specificity,
            # so a broad (op, runner) pin in an inner context overrides an outer
            # context's exact-key pin.
            broad_inner = {
                "overrides": [
                    {"op": "spec_op", "runner": "_RankedRunner", "tactic": 2},
                ]
            }
            with autotune(False, tactic_overrides=broad_inner):
                assert tuner.choose_one("spec_op", [r1, r2], cfg, inp) == (r1, 2)

    # Same rule across FLASHINFER_TACTIC_OVERRIDES (outer) and context kwarg (inner):
    # a broad (op, runner) context pin overrides an exact-key env-file pin.
    env_path = tmp_path / "env_exact.json"
    env_path.write_text(json.dumps({exact_key: ["_AltRunner", 12]}))
    monkeypatch.setenv("FLASHINFER_TACTIC_OVERRIDES", str(env_path))
    env_tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", env_tuner)
    assert env_tuner.choose_one("spec_op", [r1, r2], cfg, inp) == (r2, 12)
    with autotune(
        False,
        tactic_overrides={
            "overrides": [{"op": "spec_op", "runner": "_RankedRunner", "tactic": 1}]
        },
    ):
        assert env_tuner.choose_one("spec_op", [r1, r2], cfg, inp) == (r1, 1)
    assert env_tuner.choose_one("spec_op", [r1, r2], cfg, inp) == (r2, 12)
    assert profiled == []


def test_save_configs_roundtrip_as_tactic_overrides_with_compound_tactics(
    tuner_env, monkeypatch, tmp_path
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

    # Reuse saved save_configs() file directly via FLASHINFER_TACTIC_OVERRIDES.
    profiled.clear()
    monkeypatch.setenv("FLASHINFER_TACTIC_OVERRIDES", cache_path)
    env_tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", env_tuner)
    assert env_tuner.may_select_runner_class("_RankedRunner")
    assert env_tuner._has_tune_data("compound_op")
    with autotune(True):
        assert env_tuner.choose_one("compound_op", [r1], cfg, inp) == (r1, cublas_desc)
    assert profiled == []

    # Also test compound cuDNN descriptor via context tactic_overrides JSON file.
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
        assert env_tuner.choose_one("compound_op", [r1, r2], cfg, inp) == (
            r2,
            cudnn_desc,
        )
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
    r1 = _RankedRunner([0, 1, 2])
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]

    # Mismatched _metadata -> ignored safely (falls back to default -1 in replay).
    mismatch_path = tmp_path / "wrong_gpu.json"
    mismatch_path.write_text(
        json.dumps(
            {
                "_metadata": {"gpu": "OtherGPU"},
                "overrides": [{"op": "x", "runner": "_RankedRunner", "tactic": 1}],
            }
        )
    )
    with autotune(False, tactic_overrides=mismatch_path):
        assert not tuner._has_active_tactic_overrides()
        assert tuner.choose_one("x", [r1], cfg, inp) == (r1, -1)

    # Wildcard _metadata matches.
    wildcard = {
        "_metadata": {"gpu": "*"},
        "overrides": [{"op": "x", "runner": "_RankedRunner", "tactic": 1}],
    }
    with autotune(False, tactic_overrides=wildcard):
        assert tuner._has_active_tactic_overrides()
        assert tuner.choose_one("x", [r1], cfg, inp) == (r1, 1)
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
        with pytest.raises(ValueError), autotune(False, tactic_overrides=bad_payload):
            pass

    with pytest.raises(TypeError), autotune(False, tactic_overrides=12345):  # type: ignore[arg-type]
        pass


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


def test_json_to_tactic_and_shared_legacy_cudnn_filtering(tuner_env, tmp_path):
    from flashinfer.autotuner import _json_to_tactic

    assert _json_to_tactic((42, [[1, 0], [2, 3]])) == (42, ((1, 0), (2, 3)))

    tuner, profiled = tuner_env
    # Legacy cuDNN integer plan indices (>= 0) must be filtered out identically
    # by both load_configs() and tactic_overrides (shared exact-key parser).
    exact_legacy = {
        "('fp8_gemm', 'CudnnFp8GemmRunner', ((1, 16, 64),), ())": [
            "CudnnFp8GemmRunner",
            0,
        ],
    }
    legacy_file = tmp_path / "legacy_cudnn.json"
    legacy_file.write_text(json.dumps(exact_legacy))
    assert tuner.load_configs(str(legacy_file)) is True
    assert not tuner._file_configs

    legacy_payload = {
        "overrides": [
            {"op": "bf16_gemm", "runner": "CudnnBf16GemmRunner", "tactic": 3},
        ],
        **exact_legacy,
    }
    with autotune(False, tactic_overrides=legacy_payload):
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

    # Unsorted knob pairs, duplicate knob IDs, and legacy integer plan indices
    # must be rejected so blocklist identity and cuDNN plan dispatch agree.
    assert not gemm_base._is_valid_cudnn_engine_knob_tactic((3, ((5, 2), (1, 0))))
    assert not gemm_base._is_valid_cudnn_engine_knob_tactic((3, ((1, 0), (1, 0))))
    assert not gemm_base._is_valid_cudnn_engine_knob_tactic((3, ((1, 0), (1, 2))))
    assert not gemm_base._is_valid_cudnn_engine_knob_tactic((-1, ()))
    assert not gemm_base._is_valid_cudnn_engine_knob_tactic((True, ()))

    # Every cuDNN engine+knob GEMM runner enforces the same canonical validator
    # (rejecting legacy integer plan indices like 0 or 3, while allowing -1).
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
        assert not runner.validate_tactic([], 0)
        assert not runner.validate_tactic([], 3)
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

    with autotune(False, tactic_overrides=str(legacy_file)):
        assert tuner.choose_one("legacy_moe_op", [runner], cfg, inp) == (runner, 2)
    assert runner.validate_cached_calls == 1
    assert runner.validate_tactic_calls == 0

    with autotune(True, tactic_overrides=str(legacy_file)):
        assert tuner.choose_one("legacy_moe_op", [runner], cfg, inp) == (runner, 2)
    assert profiled == []
    assert runner.validate_cached_calls == 3  # profile check + final selection

    rejecting_runner = _LegacyMoeRunner(allow_cached=False)
    with autotune(False, tactic_overrides=str(legacy_file)):
        assert tuner.choose_one("legacy_moe_op", [rejecting_runner], cfg, inp) == (
            rejecting_runner,
            -1,
        )
    assert rejecting_runner.validate_cached_calls == 1
    assert rejecting_runner.validate_tactic_calls == 0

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


def test_nested_compound_stage_override_skipped_with_one_time_warning(
    tuner_env, monkeypatch
):
    """Nested stage overrides are skipped with a one-time warning instead of raising."""
    tuner, profiled = tuner_env
    inner = _RankedRunner([0, 1, 2])
    stage_cfg = TuningConfig()
    parent_cfg = _dynamic_config((4, 8))
    inp = [torch.zeros(4, 8)]

    warnings: list[str] = []
    monkeypatch.setattr(autotuner_mod.logger, "warning", warnings.append)

    class _CompoundRunner(TunableRunner):
        def __init__(self, k: int = 2):
            self._k = k

        def get_valid_tactics(self, inputs, profile):
            g1 = tuner.rank_tactics(
                "stage_gemm1", [inner], stage_cfg, inputs, k=self._k
            )
            return [(t, 0) for t in g1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return inputs[0]

    parent = _CompoundRunner(k=2)
    parent_k1 = _CompoundRunner(k=1)

    # Unrelated override during compound tuning emits zero warnings.
    unrelated_pin = {
        "overrides": [{"op": "other_op", "runner": "_RankedRunner", "tactic": 2}]
    }
    with autotune(True, tactic_overrides=unrelated_pin):
        assert tuner.choose_one("compound_op", [parent], parent_cfg, inp) == (
            parent,
            (0, 0),
        )
    assert warnings == []

    # Matching stage override is skipped (not applied, does not raise) across
    # multiple buckets and both k=2 and k=1 delegation, warning at most once
    # per (outer_op, stage_op).
    tuner.clear_cache()
    profiled.clear()
    stage_pin = {
        "overrides": [
            {"op": "stage_gemm1", "runner": "_RankedRunner", "tactic": 2},
        ]
    }
    with autotune(True, tactic_overrides=stage_pin):
        # Stage tuned normally (winner 0, NOT overridden to 2).
        assert tuner.choose_one("compound_op", [parent], parent_cfg, inp) == (
            parent,
            (0, 0),
        )
        tuner.clear_cache()
        assert tuner.choose_one("compound_op", [parent_k1], parent_cfg, inp) == (
            parent_k1,
            (0, 0),
        )
        tuner.clear_cache()
        assert tuner.rank_tactics(
            "compound_rank_op", [parent], stage_cfg, inp, k=2
        ) == [
            (0, 0),
            (1, 0),
        ]
    stage_warnings = [w for w in warnings if "stage_gemm1" in w]
    assert len(stage_warnings) == 2  # once for compound_op, once for compound_rank_op
    assert any("compound_op" in w for w in stage_warnings)
    assert any("compound_rank_op" in w for w in stage_warnings)

    # Standalone (non-nested) rank_tactics still honors the override cleanly.
    tuner.clear_cache()
    profiled.clear()
    with autotune(True, tactic_overrides=stage_pin):
        assert tuner.rank_tactics("stage_gemm1", [inner], stage_cfg, inp, k=2) == [2]
        assert tuner.rank_tactics("stage_gemm1", [inner], stage_cfg, inp, k=1) == [2]
    assert profiled == []

    # Pinning the outer compound op and its compound tactic directly works cleanly
    # for both choose_one and rank_tactics(k>1).
    outer_pin = {
        "overrides": [
            {"op": "compound_op", "runner": "_CompoundRunner", "tactic": [2, 0]},
        ]
    }
    with autotune(True, tactic_overrides=outer_pin):
        assert tuner.choose_one("compound_op", [parent], stage_cfg, inp) == (
            parent,
            (2, 0),
        )
        assert tuner.rank_tactics("compound_op", [parent], stage_cfg, inp, k=2) == [
            (2, 0)
        ]
    assert len(tuner.profiling_cache) == 0
    assert len(tuner._ranked_cache()) == 0
    assert profiled == []


def test_mla_cake_memo_state_bypasses_scoped_tactic_overrides(
    tuner_env, monkeypatch, tmp_path
):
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

    # Loading env overrides at AutoTuner init advances winner-source generation.
    env_path = tmp_path / "mla_env_pin.json"
    env_path.write_text(json.dumps(pin))
    monkeypatch.setenv("FLASHINFER_TACTIC_OVERRIDES", str(env_path))
    env_tuner = AutoTuner()
    loaded_state = mla_core._mla_cake_memo_state(env_tuner)
    assert loaded_state is not None
    assert loaded_state != base_state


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

        # 2. Enter distributed tuning and trigger rank-1 MemoryError in each prep phase.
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


def test_distributed_override_disagreement_preserves_shared_cache(tmp_path):
    from tests.comm.test_helpers.distributed import file_rendezvous, run_processes

    with file_rendezvous() as init_method:
        run_processes(
            _dist_override_worker,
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


# ---------------------------------------------------------------------------
# Exhaustive max_candidates=0 policy satisfaction
# ---------------------------------------------------------------------------


def test_policy_satisfies_asymmetric_exhaustive_search():
    base = (
        "cuda_graph_profile_replays",
        1,
        "l2_cache_policy",
        "hot",
    )
    full = base + ("candidate_search", "full")
    other_l2 = (
        "cuda_graph_profile_replays",
        1,
        "l2_cache_policy",
        "cold",
    )
    other_full = other_l2 + ("candidate_search", "full")
    individual = base + ("cuda_graph_timing_mode", "individual")
    individual_full = individual + ("candidate_search", "full")

    assert AutoTuner._policy_satisfies(base, base)
    assert AutoTuner._policy_satisfies(full, full)
    assert AutoTuner._policy_satisfies(full, base)
    assert AutoTuner._policy_satisfies(individual_full, individual)

    assert not AutoTuner._policy_satisfies(None, base)
    assert not AutoTuner._policy_satisfies(base, full)
    assert not AutoTuner._policy_satisfies(other_full, base)
    assert not AutoTuner._policy_satisfies(full, other_l2)
    assert not AutoTuner._policy_satisfies(individual_full, base)
    assert not AutoTuner._policy_satisfies(full, individual)
    assert not AutoTuner._policy_satisfies(full + ("candidate_search", "full"), full)


def test_exhaustive_cache_satisfies_strict_replay_and_default_budget(
    tuner_env, tmp_path, monkeypatch
):
    tuner, profiled = tuner_env
    runner = _RankedRunner(list(range(30)), ranked=list(range(29, -1, -1)))
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]
    cache_root = tmp_path / "v2_cache"

    # Offline exhaustive tune finds true global best (0), not heuristic top-16.
    with autotune_v2(
        mode="tune", cache_root=cache_root, cache_scope="context", max_candidates=0
    ):
        assert tuner.choose_one("full_replay_op", [runner], cfg, inp) == (runner, 0)
        full_policy = AutoTuner._profiling_policy(cfg)
    assert full_policy[-2:] == ("candidate_search", "full")
    assert len(profiled) == 31
    assert {t for _, t in profiled} == {-1, *range(30)}

    # Warm in-memory strict replay (default max_candidates=None -> 16) hits.
    profiled.clear()
    with autotune_v2(
        mode="replay", cache_root=cache_root, cache_scope="context", strict_replay=True
    ):
        assert tuner.choose_one("full_replay_op", [runner], cfg, inp) == (runner, 0)
    assert profiled == []

    # Cold disk reload strict replay hits and preserves exhaustive provenance.
    fresh = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", fresh)
    with autotune_v2(
        mode="replay", cache_root=cache_root, cache_scope="context", strict_replay=True
    ):
        assert fresh.choose_one("full_replay_op", [runner], cfg, inp) == (runner, 0)
        assert list(fresh._profiling_cache_policies.values()) == [full_policy]
    assert profiled == []

    # Default-budget incremental tune reuses exhaustive winner without overwriting.
    with autotune_v2(mode="tune", cache_root=cache_root, cache_scope="context"):
        assert fresh.choose_one("full_replay_op", [runner], cfg, inp) == (runner, 0)
    assert profiled == []
    entry_files = list(cache_root.rglob("*.json"))
    entries = [json.loads(f.read_text()) for f in entry_files]
    matched = [e for e in entries if isinstance(e, dict) and "profiling_policy" in e]
    assert matched
    assert tuple(matched[0]["profiling_policy"]) == full_policy

    # Different timing objective (cold L2) still misses strict replay and retunes.
    cold_cfg = TuningConfig(use_cold_l2_cache=True)
    with (
        pytest.raises(RuntimeError, match="policy_mismatch"),
        autotune_v2(
            mode="replay",
            cache_root=cache_root,
            cache_scope="context",
            strict_replay=True,
        ),
    ):
        fresh.choose_one("full_replay_op", [runner], cold_cfg, inp)


def test_exhaustive_v1_saved_config_satisfies_bounded_tune(
    tuner_env, tmp_path, monkeypatch
):
    tuner, profiled = tuner_env
    runner = _RankedRunner(list(range(30)), ranked=list(range(29, -1, -1)))
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]
    cache_path = str(tmp_path / "v1_cache.json")

    with autotune(True, cache=cache_path, max_candidates=0):
        full_policy = AutoTuner._profiling_policy(cfg)
        assert tuner.choose_one("v1_full_op", [runner], cfg, inp) == (runner, 0)
    assert len(profiled) == 30

    # Fresh tuner loading v1 file reuses exhaustive winner under bounded budget.
    fresh = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", fresh)
    profiled.clear()
    with autotune(True, cache=cache_path, max_candidates=4):
        assert fresh.choose_one("v1_full_op", [runner], cfg, inp) == (runner, 0)
        assert list(fresh._file_config_policies.values()) == [full_policy]
    assert profiled == []

    # Different timing objective still retunes.
    cold_cfg = TuningConfig(use_cold_l2_cache=True)
    with autotune(True, cache=cache_path, max_candidates=4):
        assert fresh.choose_one("v1_full_op", [runner], cold_cfg, inp) == (runner, 26)
    assert len(profiled) == 4


def test_rank_tactics_exhaustive_reuse_and_winner_preservation(
    tuner_env, tmp_path, monkeypatch
):
    tuner, profiled = tuner_env
    runner = _RankedRunner(list(range(30)), ranked=list(range(29, -1, -1)))
    cfg = TuningConfig()
    inp = [torch.zeros(4, 8)]

    # 1. Exhaustive rank_tactics satisfies later bounded rank_tactics with 0 profiling.
    with autotune(True, max_candidates=0):
        full_policy = AutoTuner._profiling_policy(cfg)
        assert tuner.rank_tactics("rank_full_op", [runner], cfg, inp, k=3) == [0, 1, 2]
    assert len(profiled) == 30

    profiled.clear()
    with autotune(True, max_candidates=5):
        assert tuner.rank_tactics("rank_full_op", [runner], cfg, inp, k=2) == [0, 1]
    assert profiled == []
    cached_entry = next(iter(tuner._ranked_cache().values()))
    assert cached_entry[0][0] == full_policy

    # 2. Loading blocklist invalidates cached exhaustive ranking on bounded lookup.
    bl_path = str(tmp_path / "rank_bl.json")
    TacticsBlocklist.save(bl_path, {"rank_full_op::_RankedRunner": [2]})
    tuner._blocklist.load(bl_path)
    profiled.clear()
    with autotune(True, max_candidates=5):
        ranked_after_bl = tuner.rank_tactics("rank_full_op", [runner], cfg, inp, k=2)
    assert 2 not in ranked_after_bl
    assert len(profiled) == 5
    # Non-winner tactic 2 was blocked, so exhaustive winner (0) and policy stay intact.
    assert list(tuner._profiling_cache_policies.values()) == [full_policy]
    assert next(iter(tuner._winner_cache().values()))[0] == 0

    # Blocking winner tactic 0 itself allows bounded rank_tactics to replace it.
    winner_tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", winner_tuner)
    profiled.clear()
    with autotune(True, max_candidates=0):
        assert winner_tuner.rank_tactics("rank_bl_win_op", [runner], cfg, inp, k=3) == [
            0,
            1,
            2,
        ]
    assert len(profiled) == 30
    TacticsBlocklist.save(bl_path, {"rank_bl_win_op::_RankedRunner": [0]})
    winner_tuner._blocklist.load(bl_path)
    profiled.clear()
    with autotune(True, max_candidates=5):
        ranked_after_winner_bl = winner_tuner.rank_tactics(
            "rank_bl_win_op", [runner], cfg, inp, k=2
        )
    assert 0 not in ranked_after_winner_bl
    assert len(profiled) == 5
    assert (
        next(iter(winner_tuner._winner_cache().values()))[0]
        == ranked_after_winner_bl[0]
    )

    # 3. Bounded rank_tactics after exhaustive choose_one keeps exhaustive winner
    #    in memory and in managed v2 store, while still returning top-k ranked tactics.
    cache_root = tmp_path / "rank_preserve_v2"
    fresh = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", fresh)
    profiled.clear()
    with autotune_v2(
        mode="tune", cache_root=cache_root, cache_scope="context", max_candidates=0
    ):
        assert fresh.choose_one("preserve_op", [runner], cfg, inp) == (runner, 0)
    assert len(profiled) == 31

    profiled.clear()
    with autotune_v2(
        mode="tune", cache_root=cache_root, cache_scope="context", max_candidates=5
    ):
        assert fresh.rank_tactics("preserve_op", [runner], cfg, inp, k=2) == [25, 26]
        assert list(fresh._profiling_cache_policies.values()) == [full_policy]
        assert next(iter(fresh._winner_cache().values()))[0] == 0
    assert len(profiled) == 5

    # Cold replay under exhaustive policy still hits winner 0 without retuning.
    reloaded = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", reloaded)
    profiled.clear()
    with autotune_v2(
        mode="replay",
        cache_root=cache_root,
        cache_scope="context",
        strict_replay=True,
        max_candidates=0,
    ):
        assert reloaded.choose_one("preserve_op", [runner], cfg, inp) == (runner, 0)
    assert profiled == []

    # Cold bounded rank_tactics against managed store also preserves on-disk winner.
    with autotune_v2(
        mode="tune", cache_root=cache_root, cache_scope="context", max_candidates=5
    ):
        assert reloaded.rank_tactics("preserve_op", [runner], cfg, inp, k=2) == [25, 26]
    assert profiled[-1][1] in range(25, 30)
    cold_check = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", cold_check)
    profiled.clear()
    with autotune_v2(
        mode="replay",
        cache_root=cache_root,
        cache_scope="context",
        strict_replay=True,
        max_candidates=0,
    ):
        assert cold_check.choose_one("preserve_op", [runner], cfg, inp) == (runner, 0)
    assert profiled == []


def _dist_preserve_worker(
    rank: int, world: int, init_method: str, root_str: str, mode: str
) -> None:
    import datetime
    from pathlib import Path as _Path

    import torch.distributed as dist

    from flashinfer.autotuner import (
        AutoTuner,
        TunableRunner,
        TuningConfig,
        autotune,
    )
    from flashinfer.autotuner.autotuner import set_autotune_process_group

    class _DistPoolRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            # Bounded max_candidates=2 selects [2, 3], while exhaustive covers 0 and 1.
            return [2, 3, 0, 1]

        def rank_tactics_heuristic(self, inputs, profile, tactics):
            return [2, 3, 0, 1]

        def get_tactic_cache_key(self, inputs):
            return ("pool", (0, 1, 2, 3))

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            return inputs[0]

    torch.cuda.is_current_stream_capturing = lambda: False

    def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
        # Tactic 0 is fastest overall (exhaustive); tactic 2 is fastest in [2, 3].
        order = {0: 0.5, 1: 3.0, 2: 1.0, 3: 2.0, -1: 9.0}
        return order.get(tactic, 9.0)

    AutoTuner._profile_single_kernel = profile

    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        tuner = AutoTuner()
        AutoTuner._instance = tuner
        runner = _DistPoolRunner()
        cfg = TuningConfig(use_cold_l2_cache=False)
        inp = [torch.zeros(4, 8)]
        root = _Path(root_str)
        set_autotune_process_group(dist.group.WORLD)

        if mode == "one_missing":
            # Rank 0 has exhaustive winner 0; rank 1 has no cached winner.
            if rank == 0:
                set_autotune_process_group(None)
                with autotune(True, max_candidates=0):
                    assert tuner.choose_one("dp_op", [runner], cfg, inp) == (runner, 0)
                set_autotune_process_group(dist.group.WORLD)
            dist.barrier()
            # Force bounded ranking shortlist to miss by using a narrower shortlist
            # via tactic budget helper override that returns [2, 3] for bounded calls.
            with autotune(True, max_candidates=2):
                ranked = tuner.rank_tactics("dp_op", [runner], cfg, inp, k=2)
            assert ranked == [2, 3]
            dist.barrier()
            with autotune(False):
                served = tuner.choose_one("dp_op", [runner], cfg, inp)
            assert served == (runner, 2), f"rank {rank} served {served}"
        elif mode == "different_winners":
            # Rank 0 has exhaustive winner 0; rank 1 has exhaustive winner 1.
            desired = 0 if rank == 0 else 1

            def profile_local(self, r, inputs, tactic, tc, **kw):
                return 0.5 if tactic == desired else 5.0

            AutoTuner._profile_single_kernel = profile_local
            set_autotune_process_group(None)
            with autotune(True, max_candidates=0):
                assert tuner.choose_one("dp_op", [runner], cfg, inp) == (
                    runner,
                    desired,
                )
            set_autotune_process_group(dist.group.WORLD)
            AutoTuner._profile_single_kernel = profile
            dist.barrier()
            with autotune(True, max_candidates=2):
                ranked = tuner.rank_tactics("dp_op", [runner], cfg, inp, k=2)
            assert ranked == [2, 3]
            dist.barrier()
            with autotune(False):
                served = tuner.choose_one("dp_op", [runner], cfg, inp)
            assert served == (runner, 2), f"rank {rank} served {served}"
        elif mode == "same_winner":
            with autotune(True, max_candidates=0):
                assert tuner.choose_one("dp_op", [runner], cfg, inp) == (runner, 0)
            full_policy = next(iter(tuner._profiling_cache_policies.values()))
            dist.barrier()
            with autotune(True, max_candidates=2):
                ranked = tuner.rank_tactics("dp_op", [runner], cfg, inp, k=2)
            assert ranked == [2, 3]
            assert next(iter(tuner._profiling_cache_policies.values())) == full_policy
            dist.barrier()
            with autotune(False):
                served = tuner.choose_one("dp_op", [runner], cfg, inp)
            assert served == (runner, 0), f"rank {rank} served {served}"
        elif mode == "warm_hit_different_winners":
            # Each rank independently preserves a different exhaustive winner (0 vs 1)
            # AND populates the exact same warm bounded shortlist [2, 3].
            desired = 0 if rank == 0 else 1

            def profile_local(self, r, inputs, tactic, tc, **kw):
                return 0.5 if tactic == desired else 5.0

            AutoTuner._profile_single_kernel = profile_local
            set_autotune_process_group(None)
            with autotune(True, max_candidates=0):
                assert tuner.choose_one("dp_op", [runner], cfg, inp) == (
                    runner,
                    desired,
                )
            AutoTuner._profile_single_kernel = profile
            with autotune(True, max_candidates=2):
                assert tuner.rank_tactics("dp_op", [runner], cfg, inp, k=2) == [2, 3]
            with autotune(False):
                assert tuner.choose_one("dp_op", [runner], cfg, inp) == (
                    runner,
                    desired,
                )
            set_autotune_process_group(dist.group.WORLD)
            dist.barrier()
            # Repeating bounded rank_tactics under a tuning group hits the warm
            # shortlist locally, but must detect divergent serving winners and
            # publish the shared winner 2 on both ranks.
            with autotune(True, max_candidates=2):
                ranked = tuner.rank_tactics("dp_op", [runner], cfg, inp, k=2)
            assert ranked == [2, 3]
            dist.barrier()
            with autotune(False):
                served = tuner.choose_one("dp_op", [runner], cfg, inp)
            assert served == (runner, 2), f"rank {rank} served {served}"
        elif mode == "shadowed_file":
            # Both ranks load the same exhaustive v1 file winner (0), shadowed by
            # different valid bounded in-memory winners (rank 0 -> 2, rank 1 -> 3).
            # Preservation must follow serving precedence (memory first) rather
            # than agreeing on the shadowed file winner and leaving divergent serving.
            v1_path = str(root / "shared_exhaustive_v1.json")
            root.mkdir(parents=True, exist_ok=True)
            if rank == 0:
                seed_tuner = AutoTuner()
                AutoTuner._instance = seed_tuner
                set_autotune_process_group(None)
                with autotune(True, max_candidates=0):
                    assert seed_tuner.choose_one("dp_op", [runner], cfg, inp) == (
                        runner,
                        0,
                    )
                seed_tuner.save_configs(v1_path)
                AutoTuner._instance = tuner
            dist.barrier()

            desired_mem = 2 if rank == 0 else 3

            def profile_mem(self, r, inputs, tactic, tc, **kw):
                return 0.5 if tactic == desired_mem else 5.0

            AutoTuner._profile_single_kernel = profile_mem
            set_autotune_process_group(None)
            with autotune(True, max_candidates=2):
                assert tuner.choose_one("dp_op", [runner], cfg, inp) == (
                    runner,
                    desired_mem,
                )
            tuner.load_configs(v1_path)
            assert tuner._file_configs
            with autotune(False):
                assert tuner.choose_one("dp_op", [runner], cfg, inp) == (
                    runner,
                    desired_mem,
                )

            AutoTuner._profile_single_kernel = profile
            set_autotune_process_group(dist.group.WORLD)
            dist.barrier()
            with autotune(True, max_candidates=2):
                ranked = tuner.rank_tactics("dp_op", [runner], cfg, inp, k=2)
            assert ranked == [2, 3]
            dist.barrier()
            with autotune(False):
                served = tuner.choose_one("dp_op", [runner], cfg, inp)
            assert served == (runner, 2), f"rank {rank} served {served}"
        del root
    finally:
        set_autotune_process_group(None)
        dist.destroy_process_group()


def test_stronger_winner_preservation_requires_coverage_validity_and_group_agreement(
    tmp_path, monkeypatch
):
    import multiprocessing as mp

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # 1. Stale tactic-pool coverage must NOT block publishing the new winner
    #    (in memory, v1 config file, and managed v2 store).
    class _ExpandingPoolRunner(TunableRunner):
        def __init__(self):
            self.pool = (0, 1, 2)

        def __hash__(self):
            return object.__hash__(self)

        def __eq__(self, other):
            return self is other

        def get_valid_tactics(self, inputs, profile):
            return list(self.pool)

        def get_tactic_cache_key(self, inputs):
            return ("pool", self.pool)

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            return inputs[0]

    times = {0: 1.0, 1: 2.0, 2: 3.0, 3: 0.25, -1: 9.0}
    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        lambda self, runner, inputs, tactic, cfg, **kw: times[tactic],
    )
    cfg = TuningConfig(use_cold_l2_cache=False)
    inp = [torch.zeros(4, 8)]

    for source in ("memory", "v1_file", "managed_v2"):
        runner = _ExpandingPoolRunner()
        tuner = AutoTuner()
        monkeypatch.setattr(AutoTuner, "_instance", tuner)
        cache_root = tmp_path / f"cov_{source}"
        if source == "managed_v2":
            with autotune_v2(
                mode="tune",
                cache_root=cache_root,
                cache_scope="context",
                max_candidates=0,
            ):
                assert tuner.choose_one("cov_op", [runner], cfg, inp) == (runner, 0)
        else:
            with autotune(True, max_candidates=0):
                assert tuner.choose_one("cov_op", [runner], cfg, inp) == (runner, 0)
            if source == "v1_file":
                v1_path = str(cache_root / "v1.json")
                cache_root.mkdir(parents=True, exist_ok=True)
                tuner.save_configs(v1_path)
                tuner = AutoTuner()
                monkeypatch.setattr(AutoTuner, "_instance", tuner)
                tuner.load_configs(v1_path)

        original_mem_key = (
            next(iter(tuner._winner_cache().keys())) if source == "memory" else None
        )
        runner.pool = (0, 1, 2, 3)
        if source == "memory":
            assert original_mem_key is not None
            current_key = AutoTuner._get_cache_key(
                "cov_op",
                runner,
                tuple(tuple(t.shape) for t in inp),
                cfg,
                runner.get_cache_key_extras(inp),
            )
            assert current_key == original_mem_key
            assert current_key in tuner._winner_cache()
        if source == "managed_v2":
            with autotune_v2(
                mode="tune",
                cache_root=cache_root,
                cache_scope="context",
                max_candidates=4,
            ):
                assert tuner.rank_tactics("cov_op", [runner], cfg, inp, k=2) == [3, 0]
            with autotune_v2(
                mode="replay", cache_root=cache_root, cache_scope="context"
            ):
                assert tuner.choose_one("cov_op", [runner], cfg, inp) == (runner, 3)
        else:
            with autotune(True, max_candidates=4):
                assert tuner.rank_tactics("cov_op", [runner], cfg, inp, k=2) == [3, 0]
            with autotune(False):
                assert tuner.choose_one("cov_op", [runner], cfg, inp) == (runner, 3)

    # 2. Invalid or unresolvable exhaustive winner must NOT block publishing a
    #    valid replacement across all three cache sources.
    class _ValidatingRunner(TunableRunner):
        def __init__(self, allowed, *, fail_resolve=False):
            self.allowed = set(allowed)
            self.fail_resolve = fail_resolve

        def __hash__(self):
            return object.__hash__(self)

        def __eq__(self, other):
            return self is other

        def get_valid_tactics(self, inputs, profile):
            return sorted(self.allowed)

        def validate_tactic(self, inputs, tactic):
            return True if self.fail_resolve else (tactic in self.allowed)

        def can_resolve_tactic(self, inputs, tactic):
            return self.fail_resolve

        def resolve_tactic(self, inputs, tactic):
            if self.fail_resolve and tactic == 0:
                raise RuntimeError("cannot resolve tactic 0")
            return tactic

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            return inputs[0]

    for source in ("memory", "v1_file", "managed_v2"):
        for mode in ("invalid", "resolve_error"):
            runner = _ValidatingRunner([0, 1, 2])
            tuner = AutoTuner()
            monkeypatch.setattr(AutoTuner, "_instance", tuner)
            cache_root = tmp_path / f"val_{source}_{mode}"
            if source == "managed_v2":
                with autotune_v2(
                    mode="tune",
                    cache_root=cache_root,
                    cache_scope="context",
                    max_candidates=0,
                ):
                    assert tuner.choose_one("val_op", [runner], cfg, inp) == (runner, 0)
            else:
                with autotune(True, max_candidates=0):
                    assert tuner.choose_one("val_op", [runner], cfg, inp) == (runner, 0)
                if source == "v1_file":
                    v1_path = str(cache_root / "v1.json")
                    cache_root.mkdir(parents=True, exist_ok=True)
                    tuner.save_configs(v1_path)
                    tuner = AutoTuner()
                    monkeypatch.setattr(AutoTuner, "_instance", tuner)
                    tuner.load_configs(v1_path)

            original_mem_key = (
                next(iter(tuner._winner_cache().keys())) if source == "memory" else None
            )
            runner.allowed = {1, 2}
            if mode == "resolve_error":
                runner.fail_resolve = True
            if source == "memory":
                assert original_mem_key is not None
                current_key = AutoTuner._get_cache_key(
                    "val_op",
                    runner,
                    tuple(tuple(t.shape) for t in inp),
                    cfg,
                    runner.get_cache_key_extras(inp),
                )
                assert current_key == original_mem_key
                assert current_key in tuner._winner_cache()
            if source == "managed_v2":
                with autotune_v2(
                    mode="tune",
                    cache_root=cache_root,
                    cache_scope="context",
                    max_candidates=2,
                ):
                    assert tuner.rank_tactics("val_op", [runner], cfg, inp, k=2) == [
                        1,
                        2,
                    ]
                with autotune_v2(
                    mode="replay", cache_root=cache_root, cache_scope="context"
                ):
                    assert tuner.choose_one("val_op", [runner], cfg, inp) == (runner, 1)
            else:
                with autotune(True, max_candidates=2):
                    assert tuner.rank_tactics("val_op", [runner], cfg, inp, k=2) == [
                        1,
                        2,
                    ]
                with autotune(False):
                    assert tuner.choose_one("val_op", [runner], cfg, inp) == (runner, 1)

    # 3. Serving-source precedence: an incompatible in-memory entry shadows an
    #    exhaustive v1 file entry during ordinary serving, so bounded ranking
    #    must replace it rather than treating the shadowed file entry as preserved.
    shadow_tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", shadow_tuner)
    shadow_runner = _RankedRunner([0, 1, 2], ranked=[1, 2, 0])
    shadow_v1 = str(tmp_path / "shadow_v1.json")
    hot_cfg = TuningConfig(use_cold_l2_cache=False)
    cold_cfg = TuningConfig(use_cold_l2_cache=True)
    with autotune(True, max_candidates=0):
        assert shadow_tuner.choose_one("shadow_op", [shadow_runner], hot_cfg, inp) == (
            shadow_runner,
            0,
        )
    shadow_tuner.save_configs(shadow_v1)

    shadow_tuner2 = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", shadow_tuner2)
    # Seed cold-L2 winner 2 into memory first, then load hot-L2 exhaustive winner 0
    # from the v1 file so memory shadows the file entry during ordinary serving.
    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        lambda self, runner, inputs, tactic, tc, **kw: 0.1 if tactic == 2 else 5.0,
    )
    with autotune(True, max_candidates=2):
        assert shadow_tuner2.choose_one(
            "shadow_op", [shadow_runner], cold_cfg, inp
        ) == (shadow_runner, 2)
    shadow_tuner2.load_configs(shadow_v1)
    assert shadow_tuner2._file_configs  # ensure file entry is present alongside memory
    # Now hot-L2 bounded ranking prefers [1, 2]; it must publish 1 so serving
    # selects 1 rather than keeping the shadowed cold-L2 winner 2.
    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        lambda self, runner, inputs, tactic, tc, **kw: times[tactic],
    )
    with autotune(True, max_candidates=2):
        assert shadow_tuner2.rank_tactics(
            "shadow_op", [shadow_runner], hot_cfg, inp, k=2
        ) == [1, 2]
    with autotune(False):
        assert shadow_tuner2.choose_one("shadow_op", [shadow_runner], hot_cfg, inp) == (
            shadow_runner,
            1,
        )

    # 4. v1 fallback coverage: a runner with a tactic-pool signature that
    #    explicitly enumerates -1 records race_default=False during exhaustive
    #    v1 choose_one; bounded rank_tactics must still preserve winner 0.
    class _V1DefaultPoolRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile):
            return [-1, 1, 2, 0]

        def rank_tactics_heuristic(self, inputs, profile, tactics):
            return [-1, 1, 2, 0]

        def get_tactic_cache_key(self, inputs):
            return ("v1_default_pool", (-1, 0, 1, 2))

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            return inputs[0]

    v1_def_tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", v1_def_tuner)
    v1_def_runner = _V1DefaultPoolRunner()
    with autotune(True, max_candidates=0):
        assert v1_def_tuner.choose_one("v1_def_op", [v1_def_runner], hot_cfg, inp) == (
            v1_def_runner,
            0,
        )
    with autotune(True, max_candidates=3):
        assert v1_def_tuner.rank_tactics(
            "v1_def_op", [v1_def_runner], hot_cfg, inp, k=2
        ) == [1, 2]
    with autotune(False):
        assert v1_def_tuner.choose_one("v1_def_op", [v1_def_runner], hot_cfg, inp) == (
            v1_def_runner,
            0,
        )

    # 5. Distributed gloo check: different rank-local exhaustive winners (or one
    #    missing, or warm shortlist hit with different winners) must retire and
    #    publish the newly ranked winner on ALL ranks, while matching eligible
    #    exhaustive winners stay preserved.
    ctx = mp.get_context("spawn")
    for mode in (
        "one_missing",
        "different_winners",
        "same_winner",
        "warm_hit_different_winners",
        "shadowed_file",
    ):
        rdzv = f"file://{tmp_path}/dist_preserve_{mode}.rdzv"
        procs = [
            ctx.Process(
                target=_dist_preserve_worker,
                args=(rank, 2, rdzv, str(tmp_path / f"dist_{mode}"), mode),
            )
            for rank in range(2)
        ]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join(timeout=60)
            assert proc.exitcode == 0, (
                f"mode={mode} worker failed with exitcode={proc.exitcode}"
            )
