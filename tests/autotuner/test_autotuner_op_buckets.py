"""Per-op tuning buckets: ``autotune(tuning_buckets={op: buckets})``.

The buckets apply to the named ops only, stay in effect after the context and
are saved to and loaded from cache files, so lookups outside any ``autotune()``
select the winner tuned for the bucket a size maps to.
"""

import json
from pathlib import Path

import pytest
import torch

import flashinfer.autotuner.autotuner as autotuner_module
from flashinfer import autotune
from flashinfer.autotuner import AutoTuner, DynamicTensorSpec, TuningConfig
from flashinfer.utils import next_positive_power_of_2

from .utils import DummyRunner, reset_autotuner

BUCKETS = (8, 16, 24, 32)
# The tactic that wins at each profiled M; any other M prefers tactic 0.
BEST = {8: 1, 16: 2, 24: 3, 32: 4}
TACTICS = (0, 1, 2, 3, 4)

# The op's own buckets and mapping: powers of two.
CONFIG = TuningConfig(
    dynamic_tensor_specs=(
        DynamicTensorSpec(
            input_idx=(0,),
            dim_idx=(0,),
            gen_tuning_buckets=(8, 16, 32, 64),
            map_to_tuning_buckets=next_positive_power_of_2,
        ),
    ),
)


@pytest.fixture
def profiled(monkeypatch):
    """The M of every profiling call, per op; the fastest tactic is BEST[M]."""
    calls: dict[str, list[int]] = {}

    def fake_profile(self, runner, inputs, tactic, tuning_config=None, **kwargs):
        m = inputs[0].shape[0]
        calls.setdefault(runner.op, []).append(m)
        return 1.0 if tactic == BEST.get(m, 0) else 5.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return calls


def _runner(op):
    runner = DummyRunner(valid_tactics=TACTICS)
    runner.op = op
    return runner


def _choose(tuner, op, m, config=CONFIG):
    return tuner.choose_one(op, [_runner(op)], config, [torch.empty((m, 4))])[1]


def _tune(tuner, ops, tuning_buckets, round_up=True, m=32):
    with autotune(True, tuning_buckets=tuning_buckets, round_up=round_up):
        for op in ops:
            _choose(tuner, op, m)


def test_online_tuning_then_lookup_outside_the_context(profiled):
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": BUCKETS})
    assert sorted(set(profiled["bf16_gemm"])) == list(BUCKETS)
    # No context: exact M and M between buckets round up to the tuned bucket.
    calls = len(profiled["bf16_gemm"])
    for m, tactic in ((24, 3), (20, 3), (17, 3), (8, 1), (5, 1), (9, 2), (32, 4)):
        assert _choose(tuner, "bf16_gemm", m) == tactic, m
    assert len(profiled["bf16_gemm"]) == calls  # lookups profile nothing


def test_bf16_gemm_entry_covers_pdl(profiled):
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm", "bf16_gemm_pdl"], {"bf16_gemm": BUCKETS})
    assert sorted(set(profiled["bf16_gemm_pdl"])) == list(BUCKETS)
    assert _choose(tuner, "bf16_gemm_pdl", 20) == 3


def test_other_ops_keep_their_buckets_and_mapping(profiled):
    """A mixed workload: only the named op gets the buckets and round_up."""
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm", "moe"], {"bf16_gemm": BUCKETS})
    assert sorted(set(profiled["moe"])) == [8, 16, 32, 64]
    keys = {
        k.nearest_profile[0][0] for k in tuner.profiling_cache if k.custom_op == "moe"
    }
    assert keys == {8, 16, 32, 64}
    # The op's own mapping: 20 -> 32 (tuned at 32), not 24.
    assert _choose(tuner, "moe", 20) == 4


def test_out_of_range_sizes_keep_the_op_mapping(profiled):
    """#7626 / #9534: a size above the tuned range is not served by the
    largest tuned bucket; it keeps the op's own mapping (64 here, never tuned
    for this op), so it runs the fallback tactic."""
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": BUCKETS})
    assert _choose(tuner, "bf16_gemm", 40) == -1
    assert _choose(tuner, "bf16_gemm", 1000) == -1


def test_off_grid_top_bucket_is_found(profiled):
    """#8545: a top bucket off the op's grid (24, the op maps 17..32 to 32)
    serves the sizes up to it after the context."""
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": (8, 16, 24)}, m=24)
    assert _choose(tuner, "bf16_gemm", 20) == 3
    assert _choose(tuner, "bf16_gemm", 24) == 3


def test_round_down(profiled):
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": BUCKETS}, round_up=False)
    assert _choose(tuner, "bf16_gemm", 20) == 2  # floor: 16
    assert _choose(tuner, "bf16_gemm", 31) == 3  # floor: 24
    # Below the range there is no bucket to round down to: the op mapping
    # (5 -> 8) still finds the entry tuned at 8.
    assert _choose(tuner, "bf16_gemm", 5) == 1


def test_multiple_passes_add_up(profiled):
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": (8, 16)}, m=16)
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": (24, 32)})
    assert tuner._op_tuning_buckets["bf16_gemm"] == (BUCKETS, True)
    for m, tactic in ((7, 1), (12, 2), (20, 3), (30, 4)):
        assert _choose(tuner, "bf16_gemm", m) == tactic, m


def test_an_op_has_one_rounding_direction(profiled):
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": BUCKETS}, round_up=True)
    with (
        pytest.raises(ValueError, match="round_up"),
        autotune(True, tuning_buckets={"bf16_gemm": (8,)}, round_up=False),
    ):
        pass
    assert not tuner._get_override_stack() and not tuner._get_skip_ops_stack()


def test_nested_contexts(profiled):
    """Inner per-op buckets add to the outer ones; an inner tuple applies to
    every op; leaving the inner context restores the outer one."""
    tuner = reset_autotuner()
    with autotune(True, tuning_buckets={"bf16_gemm": BUCKETS}, round_up=True):
        with autotune(True, tuning_buckets={"other": (8, 24)}, round_up=True):
            _choose(tuner, "bf16_gemm", 32)
            _choose(tuner, "other", 32)
        with autotune(True, tuning_buckets=(16, 32)):
            _choose(tuner, "third", 32)
    assert sorted(set(profiled["bf16_gemm"])) == list(BUCKETS)
    assert sorted(set(profiled["other"])) == [8, 24]
    assert sorted(set(profiled["third"])) == [16, 32]
    assert _choose(tuner, "other", 20) == 3  # rounds up to 24
    # The tuple context is not kept: "third" maps with its own (pow2) mapper.
    assert _choose(tuner, "third", 20) == 4


def test_tuple_buckets_are_unchanged(profiled):
    """The tuple form still applies to every op inside the context only."""
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], BUCKETS)
    assert sorted(set(profiled["bf16_gemm"])) == list(BUCKETS)
    assert not tuner._op_tuning_buckets
    with autotune(False, tuning_buckets=BUCKETS, round_up=True):
        assert _choose(tuner, "bf16_gemm", 20) == 3
    assert _choose(tuner, "bf16_gemm", 20) == 4  # own mapping: 20 -> 32


def _fresh_tuner(monkeypatch):
    """A new AutoTuner, as in a new process."""
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    return tuner


def test_schedule_file_round_trip(profiled, tmp_path, monkeypatch):
    """Offline: the buckets are saved with the schedule; a fresh process that
    loads it with autotune(False, cache=...) looks up as the tuning did,
    without profiling."""
    monkeypatch.setattr(autotuner_module, "_collect_metadata", lambda: {"gpu": "test"})
    path = str(tmp_path / "schedule.json")
    tuner = reset_autotuner()
    with autotune(
        True, cache=path, tuning_buckets={"bf16_gemm": BUCKETS}, round_up=True
    ):
        _choose(tuner, "bf16_gemm", 32)
        _choose(tuner, "moe", 32)
    records = json.loads(Path(path).read_text())["_records"]
    assert records["autotuner.tuning_buckets"] == {
        "bf16_gemm": {"buckets": list(BUCKETS), "round_up": True}
    }

    fresh = _fresh_tuner(monkeypatch)
    calls = sum(len(v) for v in profiled.values())
    with autotune(False, cache=path, round_up=True):
        pass
    assert fresh._op_tuning_buckets == {"bf16_gemm": (BUCKETS, True)}
    for m, tactic in ((24, 3), (20, 3), (9, 2), (40, -1)):
        assert _choose(fresh, "bf16_gemm", m) == tactic, m
        assert _choose(fresh, "bf16_gemm_pdl", m) == -1  # never tuned
    assert _choose(fresh, "moe", 20) == 4
    assert sum(len(v) for v in profiled.values()) == calls


def test_legacy_schedule_without_buckets(profiled, tmp_path, monkeypatch):
    """A file without the record loads as before: the op's own mapping."""
    monkeypatch.setattr(autotuner_module, "_collect_metadata", lambda: {"gpu": "test"})
    path = str(tmp_path / "legacy.json")
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], BUCKETS)
    tuner.save_configs(path)
    assert "_records" not in json.loads(Path(path).read_text())

    fresh = _fresh_tuner(monkeypatch)
    assert fresh.load_configs(path)
    assert not fresh._op_tuning_buckets
    assert _choose(fresh, "bf16_gemm", 20) == 4  # own mapping: 20 -> 32
    assert _choose(fresh, "bf16_gemm", 24) == 4


def test_runner_mapper_matches_the_lookup(profiled):
    """Runners that bucket M themselves (cuDNN cache_m, cuBLASLt algos) get
    the per-op mapping through get_effective_map_to_tuning_buckets."""
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": BUCKETS})
    mapper = tuner.get_effective_map_to_tuning_buckets(CONFIG, custom_op="bf16_gemm")
    assert [mapper(m) for m in (5, 20, 24, 40)] == [8, 24, 24, 64]
    assert tuner.get_effective_map_to_tuning_buckets(CONFIG)(20) == 32
