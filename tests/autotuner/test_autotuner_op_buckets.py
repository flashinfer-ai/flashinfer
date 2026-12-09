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


def _choose(tuner, op, m, config=CONFIG, k=4):
    return tuner.choose_one(op, [_runner(op)], config, [torch.empty((m, k))])[1]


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
    assert set(tuner._op_tuning_buckets) == {"bf16_gemm"}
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


def test_sequential_passes(profiled):
    """Identical lists and lists within the registered one are accepted and
    keep it; buckets beyond the tuned range extend it; buckets inside the
    range or another rounding raise."""
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": BUCKETS})
    _tune(tuner, ["bf16_gemm", "bf16_gemm_pdl"], {"bf16_gemm": BUCKETS})
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": (8, 16)}, m=16)
    _tune(tuner, ["bf16_gemm"], (8, 16, 24))
    assert tuner._op_tuning_buckets == {"bf16_gemm": (BUCKETS, True)}
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": (32, 48)}, m=48)  # extends
    assert tuner._op_tuning_buckets == {"bf16_gemm": ((*BUCKETS, 48), True)}
    assert _choose(tuner, "bf16_gemm", 20) == 3  # still the winner of 24
    with pytest.raises(ValueError, match="already tuned"):
        _tune(tuner, ["bf16_gemm"], {"bf16_gemm": (8, 20)})  # 20 inside
    with pytest.raises(ValueError, match="already tuned"):
        _tune(tuner, ["bf16_gemm"], {"bf16_gemm": (4, 8)})  # below, rounding up
    with pytest.raises(ValueError, match="already tuned"):
        _tune(tuner, ["bf16_gemm_pdl"], {"bf16_gemm": BUCKETS}, round_up=False)
    assert tuner._op_tuning_buckets == {"bf16_gemm": ((*BUCKETS, 48), True)}
    assert not tuner._get_override_stack()


@pytest.mark.parametrize("order", [(8192, 32), (32, 8192)])
def test_vllm_warmup_passes(profiled, order):
    """vLLM's warmup: dummy runs of 8192 and 32 tokens under the hybrid
    buckets of each; the second pass profiles nothing it already has."""
    from flashinfer.fused_moe.utils import get_hybrid_num_tokens_buckets

    tuner = reset_autotuner()
    calls = []
    for tokens in order:
        _tune(tuner, ["moe"], get_hybrid_num_tokens_buckets(tokens), m=tokens)
        calls.append(len(profiled["moe"]))
    big = tuple(sorted(set(get_hybrid_num_tokens_buckets(8192))))
    assert tuner._op_tuning_buckets == {"moe": (big, True)}
    if order[1] == 32:
        assert calls[1] == calls[0]  # all cached
    assert _choose(tuner, "moe", 20) == 4  # the winner of 32
    assert _choose(tuner, "moe", 5000) == 0  # a tuned bucket, not the fallback


def test_override_entries_without_op_buckets(profiled):
    """Entries pushed by code that predates the per-op field (4 items, as the
    MLA tie-tolerance retry pushes) still work."""
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": BUCKETS})
    stack = tuner._get_override_stack()
    stack.append((None, False, None, 0.1))
    try:
        assert _choose(tuner, "bf16_gemm", 20) == 3
        with autotune(False, round_up=True):
            assert _choose(tuner, "bf16_gemm", 20) == 3
    finally:
        stack.pop()


def test_nested_contexts(profiled):
    """Inner per-op buckets add to the outer ones; an inner tuple applies to
    every op not named in the dict; every op keeps what it was tuned with."""
    tuner = reset_autotuner()
    with autotune(True, tuning_buckets={"bf16_gemm": BUCKETS}, round_up=True):
        with autotune(True, tuning_buckets={"other": (8, 24)}, round_up=True):
            _choose(tuner, "bf16_gemm", 32)
            _choose(tuner, "other", 32)
        with autotune(True, tuning_buckets=(16, 32)):
            _choose(tuner, "third", 32)
            _choose(tuner, "bf16_gemm", 32)  # still the dict entry
    assert sorted(set(profiled["bf16_gemm"])) == list(BUCKETS)
    assert sorted(set(profiled["other"])) == [8, 24]
    assert sorted(set(profiled["third"])) == [16, 32]
    assert tuner._op_tuning_buckets == {
        "bf16_gemm": (BUCKETS, True),
        "other": ((8, 24), True),
        "third": ((16, 32), False),  # the context-wide round_up
    }
    assert _choose(tuner, "other", 20) == 3  # up to 24
    assert _choose(tuner, "third", 20) == 2  # down to 16


def test_tuple_buckets_are_kept(profiled):
    """The tuple form tunes every op in the context with the buckets; each op
    keeps them after the context."""
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm", "moe"], BUCKETS)
    assert sorted(set(profiled["moe"])) == list(BUCKETS)
    assert tuner._op_tuning_buckets == {
        "bf16_gemm": (BUCKETS, True),
        "moe": (BUCKETS, True),
    }
    for op in ("bf16_gemm", "moe"):
        assert _choose(tuner, op, 20) == 3
        assert _choose(tuner, op, 40) == -1  # above the tuned range


def test_tuple_off_grid_top_bucket_matches_inference(profiled):
    """#8545: tuning with tuple buckets whose top (24) the op's own mapper
    never produces (it maps 17..32 to 32); inference outside the context finds
    the winner tuned at 24, and sizes above 24 are not clamped to it."""
    tuner = reset_autotuner()
    _tune(tuner, ["off_grid"], (8, 16, 24), m=24)
    keys = {
        k.nearest_profile[0][0]
        for k in tuner.profiling_cache
        if k.custom_op == "off_grid"
    }
    assert keys == {8, 16, 24}
    assert _choose(tuner, "off_grid", 24) == 3
    assert _choose(tuner, "off_grid", 20) == 3
    assert _choose(tuner, "off_grid", 30) == -1  # 32: the op's own key, untuned


def _fresh_tuner(monkeypatch):
    """A new AutoTuner, as in a new process."""
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    return tuner


def test_schedule_file_round_trip(profiled, tmp_path, monkeypatch):
    """The schedule stores the buckets and rounding; a fresh process warms up
    with autotune(False, cache=...) (no buckets or round_up passed) and selects
    the tuned winners there and afterwards, without profiling."""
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
    expected = ((24, 3), (20, 3), (9, 2), (40, -1))
    with autotune(False, cache=path):  # warmup
        assert fresh._op_tuning_buckets == {"bf16_gemm": (BUCKETS, True)}
        for m, tactic in expected:
            assert _choose(fresh, "bf16_gemm", m) == tactic, m
        assert _choose(fresh, "moe", 20) == 4  # its own mapping: 20 -> 32
    for m, tactic in expected:  # inference
        assert _choose(fresh, "bf16_gemm", m) == tactic, m
        assert _choose(fresh, "bf16_gemm_pdl", m) == -1  # never tuned
    assert _choose(fresh, "moe", 20) == 4
    assert sum(len(v) for v in profiled.values()) == calls


def test_loading_a_conflicting_schedule_raises(profiled, tmp_path, monkeypatch):
    monkeypatch.setattr(autotuner_module, "_collect_metadata", lambda: {"gpu": "test"})
    path = str(tmp_path / "schedule.json")
    tuner = reset_autotuner()
    with autotune(
        True, cache=path, tuning_buckets={"bf16_gemm": BUCKETS}, round_up=True
    ):
        _choose(tuner, "bf16_gemm", 32)
    fresh = _fresh_tuner(monkeypatch)
    _tune(fresh, ["bf16_gemm"], {"bf16_gemm": BUCKETS}, round_up=False)
    with pytest.raises(ValueError, match="already tuned"):
        fresh.load_configs(path)


def test_legacy_schedule_without_buckets(profiled, tmp_path, monkeypatch):
    """A file written before the buckets were saved loads as before: the op's
    own mapping."""
    monkeypatch.setattr(autotuner_module, "_collect_metadata", lambda: {"gpu": "test"})
    path = tmp_path / "legacy.json"
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], BUCKETS)
    tuner.save_configs(str(path))
    data = json.loads(path.read_text())
    del data["_records"]
    path.write_text(json.dumps(data))

    fresh = _fresh_tuner(monkeypatch)
    assert fresh.load_configs(str(path))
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


def test_autotuner_v2_without_identity_shares_the_v1_winners(profiled):
    """autotune_v2(persistent_cache=False) without a measurement policy uses
    the in-memory v1 winners, so their buckets apply and dict buckets are
    recorded with them; tuple buckets keep the upstream v2 handling and are
    not recorded (tests/autotuner/test_autotuner_op_buckets_v2.py covers
    managed stores and policies)."""
    from flashinfer.autotune_cache import autotune_v2

    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": BUCKETS})
    with autotune_v2(persistent_cache=False):
        mapper = tuner.get_effective_map_to_tuning_buckets(
            CONFIG, custom_op="bf16_gemm"
        )
        assert mapper(20) == 24  # the buckets of the v1 winners
        _tune(tuner, ["v2_op"], {"v2_op": (8, 24)})
        _tune(tuner, ["v2_tuple_op"], (8, 24))
    assert set(tuner._op_tuning_buckets) == {"bf16_gemm", "v2_op"}


def test_later_tuning_profiles_the_op_sizes_too(profiled):
    """After a pass with explicit buckets, autotune(True) without buckets
    profiles the op's own sizes plus the remembered buckets: an old shape
    gets only the sizes it lacks, a new shape also the buckets its lookups use;
    the winners and the mapping of the first pass stay."""
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": (8, 16, 24)}, m=24)
    assert sorted(set(profiled["bf16_gemm"])) == [8, 16, 24]
    calls = len(profiled["bf16_gemm"])
    with autotune(True):
        assert _choose(tuner, "bf16_gemm", 20) == 3  # the winner of 24, kept
        old_shape = profiled["bf16_gemm"][calls:]
        calls = len(profiled["bf16_gemm"])
        _choose(tuner, "bf16_gemm", 40, k=8)
        new_shape = profiled["bf16_gemm"][calls:]
    assert sorted(set(old_shape)) == [32, 64]  # the op's sizes it lacked
    assert sorted(set(new_shape)) == [8, 16, 24, 32, 64]
    assert tuner._op_tuning_buckets == {"bf16_gemm": ((8, 16, 24), True)}
    for k in (4, 8):
        assert _choose(tuner, "bf16_gemm", 20, k=k) == 3  # up to 24
        assert _choose(tuner, "bf16_gemm", 30, k=k) == 4  # 32: the op's own key
        assert _choose(tuner, "bf16_gemm", 40, k=k) == 0  # 64: the op's own key


def test_tuple_buckets_under_v2_keep_upstream_behavior(profiled):
    """Autotuner v2 keeps the upstream handling of tuple tuning_buckets: the
    op's own mapper builds the keys (24 -> 32) and one listed size per key is
    profiled; autotuner v1 keys by the listed sizes.  Alternating v1 and v2
    with the same buckets and config never serves one the other's config."""
    from flashinfer.autotune_cache import autotune_v2

    tuner = reset_autotuner()
    buckets = (8, 12, 16, 24)
    with autotune_v2(persistent_cache=False):
        with autotune(True, tuning_buckets=buckets, round_up=True):
            mapper = tuner.get_effective_map_to_tuning_buckets(CONFIG)
            assert [mapper(m) for m in (10, 20, 24)] == [16, 32, 32]
            assert _choose(tuner, "v2_op", 24) == 3  # profiled at 24, key 32
        assert sorted(set(profiled["v2_op"])) == [8, 16, 24]  # 12 shares key 16
        assert _choose(tuner, "v2_op", 20) == 3
    assert "v2_op" not in tuner._op_tuning_buckets

    with autotune(True, tuning_buckets=buckets, round_up=True):
        mapper = tuner.get_effective_map_to_tuning_buckets(CONFIG)
        assert [mapper(m) for m in (10, 20, 24)] == [12, 24, 24]
        _choose(tuner, "v1_op", 24)
    assert sorted(set(profiled["v1_op"])) == [8, 12, 16, 24]

    with (
        autotune_v2(persistent_cache=False),
        autotune(False, tuning_buckets=buckets, round_up=True),
    ):
        mapper = tuner.get_effective_map_to_tuning_buckets(CONFIG)
        assert [mapper(m) for m in (10, 20, 24)] == [16, 32, 32]


def test_new_buckets_are_saved_when_every_lookup_hits(profiled, tmp_path, monkeypatch):
    """A legacy schedule (winners, no bucket record) tuned again with buckets
    it already covers: every lookup hits and nothing is profiled, yet the
    buckets are saved; loading the file again rewrites nothing."""
    monkeypatch.setattr(autotuner_module, "_collect_metadata", lambda: {"gpu": "test"})
    path = tmp_path / "schedule.json"
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": BUCKETS})
    tuner.save_configs(str(path))
    data = json.loads(path.read_text())
    del data["_records"]
    path.write_text(json.dumps(data))

    fresh = _fresh_tuner(monkeypatch)
    calls = len(profiled["bf16_gemm"])
    with autotune(
        True, cache=str(path), tuning_buckets={"bf16_gemm": BUCKETS}, round_up=True
    ):
        for m in BUCKETS:
            assert _choose(fresh, "bf16_gemm", m) == BEST[m]
    assert len(profiled["bf16_gemm"]) == calls  # all cache hits
    records = json.loads(path.read_text())["_records"]
    assert records["autotuner.tuning_buckets"] == {
        "bf16_gemm": {"buckets": list(BUCKETS), "round_up": True}
    }

    saved = path.read_text()
    loaded = _fresh_tuner(monkeypatch)
    with autotune(True, cache=str(path)):
        pass
    with autotune(
        True, cache=str(path), tuning_buckets={"bf16_gemm": BUCKETS}, round_up=True
    ):
        assert _choose(loaded, "bf16_gemm", 24) == 3
    assert not loaded._dirty
    assert path.read_text() == saved  # loading and unchanged buckets: no rewrite
    for m, tactic in ((20, 3), (9, 2), (40, -1)):  # saved rounding, no context
        assert _choose(loaded, "bf16_gemm", m) == tactic, m
    assert len(profiled["bf16_gemm"]) == calls


def test_inner_base_entry_overrides_outer_pdl_entry(profiled):
    """An inner "bf16_gemm" entry covers "bf16_gemm_pdl", so it replaces an
    outer "bf16_gemm_pdl" entry; leaving the inner context restores it (here
    rounding down, so it is not joined with the buckets tuned inside)."""
    tuner = reset_autotuner()
    with autotune(False, tuning_buckets={"bf16_gemm_pdl": (8, 24)}, round_up=False):
        with autotune(True, tuning_buckets={"bf16_gemm": BUCKETS}, round_up=True):
            mapper = tuner.get_effective_map_to_tuning_buckets(
                CONFIG, custom_op="bf16_gemm_pdl"
            )
            assert mapper(12) == 16
            _choose(tuner, "bf16_gemm_pdl", 32)
        mapper = tuner.get_effective_map_to_tuning_buckets(
            CONFIG, custom_op="bf16_gemm_pdl"
        )
        assert mapper(12) == 8
    assert sorted(set(profiled["bf16_gemm_pdl"])) == list(BUCKETS)


def _save_tuned(path, buckets, round_up=True):
    tuner = reset_autotuner()
    _tune(tuner, ["bf16_gemm"], {"bf16_gemm": buckets}, round_up=round_up, m=24)
    tuner.save_configs(str(path))
    return tuner


def test_save_refuses_buckets_that_move_the_file_winners(
    profiled, tmp_path, monkeypatch
):
    """A process that did not load the file saves to it: buckets that would
    move the file's winners raise and write nothing; buckets the file's
    record covers or extends merge into it."""
    monkeypatch.setattr(autotuner_module, "_collect_metadata", lambda: {"gpu": "test"})
    path = tmp_path / "schedule.json"
    _save_tuned(path, BUCKETS)
    saved = path.read_text()
    for buckets, round_up in (((8, 20), True), (BUCKETS, False)):
        with pytest.raises(ValueError, match="Not saving configs"):
            _save_tuned(path, buckets, round_up)
        assert path.read_text() == saved

    def saved_buckets():
        records = json.loads(path.read_text())["_records"]
        return records["autotuner.tuning_buckets"]["bf16_gemm"]["buckets"]

    _save_tuned(path, (8, 16))  # within the file's record: kept whole
    assert saved_buckets() == list(BUCKETS)
    _save_tuned(path, (32, 48))  # extends it
    assert saved_buckets() == [*BUCKETS, 48]


class _Stop(Exception):
    pass


@pytest.fixture
def runner_buckets(monkeypatch):
    """(op, bucket) of every internal bucketing a runner does; the bucketing
    raises _Stop so no kernel, graph or algorithm is built."""
    from flashinfer.gemm import gemm_base

    seen = []
    real = AutoTuner.get_effective_map_to_tuning_buckets

    def spy(self, tuning_config, spec_idx=0, custom_op=None):
        mapper = real(self, tuning_config, spec_idx, custom_op)

        def stop(m):
            seen.append((custom_op, mapper(m)))
            raise _Stop

        return stop

    monkeypatch.setattr(AutoTuner, "get_effective_map_to_tuning_buckets", spy)
    monkeypatch.setattr(gemm_base, "_torch_data_type_to_cudnn_data_type", str)
    monkeypatch.setenv("FLASHINFER_DISABLE_CAKE_BF16_BMM_SWAP_AB", "1")
    return seen


def _cublaslt_runner(monkeypatch, getter, generator, factory):
    """A cuBLASLt runner of ``getter`` without building its module."""
    from types import SimpleNamespace

    from flashinfer.gemm import gemm_base

    module = SimpleNamespace(build_and_load=lambda: None)
    monkeypatch.setattr(gemm_base, generator, lambda: module)
    monkeypatch.setattr(gemm_base, "register_custom_op", lambda *a, **k: lambda f: f)
    monkeypatch.setattr(gemm_base, "register_fake_op", lambda *a, **k: lambda f: f)
    return getattr(getattr(gemm_base, getter).__wrapped__(), factory)()


def _runner_cases(monkeypatch):
    """(op, tuning config, call that buckets M=20 inside a runner)."""
    from flashinfer.gemm import gemm_base, gemm_bf16_fp4_cudnn, gemm_svdquant

    e = torch.empty
    bf16 = gemm_base._BF16_GEMM_SM100_TUNING_CONFIG
    fp8 = gemm_base._FP8_GEMM_SM100_TUNING_CONFIG
    cases = [
        (
            "fp8_gemm",
            fp8,
            lambda: gemm_base._cudnn_gemm_fp8_runner()._get_override_graph(
                e(1, 20, 64), e(1, 64, 32), e(1, 20, 32)
            ),
        ),
        (
            "fp8_gemm",
            fp8,
            lambda: _cublaslt_runner(
                monkeypatch,
                "get_gemm_module",
                "gen_gemm_module",
                "cublas_fp8_gemm_runner",
            )._get_algos([e(1, 20, 64), e(1, 64, 32), None, None, e(1, 20, 32), e(8)]),
        ),
        (
            "mxfp8_gemm",
            gemm_base._MM_MXFP8_TUNING_CONFIG,
            lambda: gemm_base._cudnn_mm_mxfp8_runner()._get_override_graph(
                e(20, 64), e(64, 32), e(20, 32)
            ),
        ),
        (
            "mxfp8_gemm",
            fp8,
            lambda: gemm_base._cudnn_gemm_mxfp8_runner()._get_override_graph(
                e(1, 20, 64), e(1, 64, 32), e(1, 20, 32)
            ),
        ),
        (
            "fp4_gemm",
            CONFIG,
            lambda: gemm_base._cudnn_gemm_fp4_runner(CONFIG)._get_override_graph(
                e(20, 32, dtype=torch.uint8),
                e(32, 32, dtype=torch.uint8),
                None,
                torch.bfloat16,
                16,
                True,
            ),
        ),
        (
            "bf16_fp4_gemm",
            CONFIG,
            lambda: gemm_bf16_fp4_cudnn._cudnn_bf16_fp4_runner(
                CONFIG
            )._get_override_graph(e(20, 64), e(32, 32), None, torch.bfloat16, 16, True),
        ),
        (
            "nvfp4_svdquant_gemm",
            gemm_svdquant._NVFP4_SVDQUANT_GEMM_TUNING_CONFIG,
            lambda: gemm_svdquant._cake_nvfp4_svdquant_offered(20, None, None),
        ),
    ]
    for pdl in (False, True):
        op = "bf16_gemm_pdl" if pdl else "bf16_gemm"
        bf16_inputs = [e(20, 64), e(64, 32), None, pdl, e(20, 32), e(8)]
        cases += [
            (
                op,
                bf16,
                lambda inputs=bf16_inputs: gemm_base._cudnn_gemm_bf16_runner(
                    True, True
                )._get_override_graph(*inputs[:5]),
            ),
            (
                op,
                bf16,
                lambda inputs=bf16_inputs: _cublaslt_runner(
                    monkeypatch,
                    "get_mm_bf16_cublaslt_module",
                    "gen_mm_bf16_cublaslt_module",
                    "cublaslt_bf16_gemm_runner",
                )._get_algos(inputs),
            ),
            (
                op,
                bf16,
                lambda pdl=pdl: gemm_base._cake_bf16_bmm_offered(
                    e(1, 20, 64), e(1, 64, 32), None, pdl, e(1, 20, 32)
                ),
            ),
        ]
    return cases


def test_runners_bucket_with_the_op_they_are_chosen_as(runner_buckets, monkeypatch):
    """Each runner that buckets M itself (cuDNN override-shape cache_m,
    cuBLASLt algorithm lists, CAKE offers) passes the op its call site gives
    choose_one, PDL included, and gets the bucket the tuner keys with."""
    from flashinfer.gemm import gemm_base

    monkeypatch.setattr(gemm_base, "_cake_bf16_bmm_serves", lambda *args: True)
    tuner = reset_autotuner()
    # 20 maps to 24 under these buckets; the configs' own mappings differ, and
    # bf16_gemm and bf16_gemm_pdl get different buckets.
    buckets = {
        op: (8, 24)
        for op in (
            "fp8_gemm",
            "mxfp8_gemm",
            "fp4_gemm",
            "bf16_fp4_gemm",
            "nvfp4_svdquant_gemm",
            "bf16_gemm_pdl",
        )
    }
    buckets["bf16_gemm"] = (8, 20, 32)
    for op, config, call in _runner_cases(monkeypatch):
        with autotune(False, tuning_buckets=buckets, round_up=True):
            expected = tuner._effective_tuning_config(op, config)
            expected = expected.dynamic_tensor_specs[0].map_to_tuning_buckets(20)
            runner_buckets.clear()
            with pytest.raises(_Stop):
                call()
        assert runner_buckets == [(op, expected)], op
        assert expected == (20 if op == "bf16_gemm" else 24), op


def test_bf16_gemm_op_follows_pdl_and_skip_ops():
    from flashinfer.gemm.gemm_base import _bf16_gemm_op

    reset_autotuner()
    assert _bf16_gemm_op(False) == "bf16_gemm"
    assert _bf16_gemm_op(True) == "bf16_gemm_pdl"
    with autotune(False, skip_ops={"bf16_gemm"}):
        assert _bf16_gemm_op(True) == "bf16_gemm"


@pytest.mark.parametrize(
    "gen", [(8, 16, 32, 64), lambda x: (8, 16, 32, 64)], ids=["static", "callable"]
)
def test_remembered_buckets_profile_one_size_per_key(profiled, gen):
    """Remembered buckets (24, 48) joined with the op's sizes (8, 16, 32, 64):
    a new shape tuned without buckets profiles one size per cache key (24, 48
    and 64 above the range), so the winners of M=8 and M=32 never take the
    keys 24 and 48."""
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=gen,
                map_to_tuning_buckets=next_positive_power_of_2,
            ),
        ),
    )
    tuner = reset_autotuner()
    with autotune(True, tuning_buckets={"bf16_gemm": (24, 48)}, round_up=True):
        _choose(tuner, "bf16_gemm", 48, config)
    assert sorted(set(profiled["bf16_gemm"])) == [24, 48]
    calls = len(profiled["bf16_gemm"])
    with autotune(True):
        _choose(tuner, "bf16_gemm", 48, config, k=8)
    assert sorted(set(profiled["bf16_gemm"][calls:])) == [24, 48, 64]
    # Winners: M=8 -> 1 and M=32 -> 4 would be wrong; 24 -> 3, 48 and 64 -> 0.
    for k in (4, 8):
        for m, tactic in ((8, 3), (20, 3), (24, 3), (32, 0), (40, 0), (48, 0)):
            assert _choose(tuner, "bf16_gemm", m, config, k=k) == tactic, (k, m)
    assert _choose(tuner, "bf16_gemm", 64, config, k=8) == 0
    assert tuner._op_tuning_buckets == {"bf16_gemm": ((24, 48), True)}


def test_joined_buckets_in_and_after_the_context(profiled, tmp_path, monkeypatch):
    """(8, 16) on one shape, then (8, 24) on another: the record is
    (8, 16, 24) and the second shape is profiled, looked up and mapped for
    runners with it in the context, after it and from the loaded file; a
    subset of the record on a third shape does the same."""
    monkeypatch.setattr(autotuner_module, "_collect_metadata", lambda: {"gpu": "test"})
    path = str(tmp_path / "schedule.json")
    tuner = reset_autotuner()
    with autotune(
        True, cache=path, tuning_buckets={"bf16_gemm": (8, 16)}, round_up=True
    ):
        _choose(tuner, "bf16_gemm", 16)
    # 16 and 24 have different winners (2 and 3).
    cases = ((5, 1), (12, 2), (16, 2), (20, 3), (24, 3))
    for k, buckets in ((8, (8, 24)), (16, (16,))):
        calls = len(profiled["bf16_gemm"])
        with autotune(
            True, cache=path, tuning_buckets={"bf16_gemm": buckets}, round_up=True
        ):
            _choose(tuner, "bf16_gemm", 24, k=k)
            assert sorted(set(profiled["bf16_gemm"][calls:])) == [8, 16, 24], k
            mapper = tuner.get_effective_map_to_tuning_buckets(
                CONFIG, custom_op="bf16_gemm_pdl"
            )
            assert [mapper(m) for m in (12, 20)] == [16, 24]
            for m, tactic in cases:
                assert _choose(tuner, "bf16_gemm", m, k=k) == tactic, (k, m)
        for m, tactic in cases:
            assert _choose(tuner, "bf16_gemm", m, k=k) == tactic, (k, m)
    assert tuner._op_tuning_buckets == {"bf16_gemm": ((8, 16, 24), True)}

    fresh = _fresh_tuner(monkeypatch)
    calls = len(profiled["bf16_gemm"])
    with autotune(False, cache=path):
        for k in (8, 16):
            for m, tactic in cases:
                assert _choose(fresh, "bf16_gemm", m, k=k) == tactic, (k, m)
    for k in (8, 16):
        for m, tactic in cases:
            assert _choose(fresh, "bf16_gemm", m, k=k) == tactic, (k, m)
    # The first shape keeps its winners.
    assert [_choose(fresh, "bf16_gemm", m) for m in (5, 12, 16)] == [1, 2, 2]
    assert len(profiled["bf16_gemm"]) == calls
