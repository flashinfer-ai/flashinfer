"""Per-op tuning buckets under autotune_v2: ``autotune_v2(tuning_buckets={op:
buckets})`` (or ``autotune(tuning_buckets={...})`` inside ``autotune_v2()``).

The buckets are kept with the winners of the active store or measurement
policy, persisted in the managed store and restored by a later attach, so
lookups map sizes as the tuning did. No GPU: profiling is monkeypatched.
"""

import json

import pytest
import torch

from flashinfer import autotune
from flashinfer.autotune_cache import (
    ManagedAutotuneCache,
    MeasurementPolicy,
    autotune_v2,
    autotune_v2_reload,
)
from flashinfer.autotuner import AutoTuner, DynamicTensorSpec, TuningConfig
from flashinfer.utils import next_positive_power_of_2

from .utils import DummyRunner, reset_autotuner

BUCKETS = (8, 16, 24, 32)
# The tactic that wins at each profiled M; any other M prefers tactic 0.
BEST = {8: 1, 16: 2, 24: 3, 32: 4}
TACTICS = (0, 1, 2, 3, 4)


def _config(gen=(8, 16, 32, 64)):
    return TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=gen,
                map_to_tuning_buckets=next_positive_power_of_2,
            ),
        ),
    )


CONFIG = _config()


def _fresh_process():
    """A new process: no winners, buckets or attached store."""
    tuner = reset_autotuner()
    tuner._managed_cache = None
    tuner._managed_stores.clear()
    tuner._managed_decoded.clear()
    return tuner


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "default"))
    monkeypatch.setattr(
        "flashinfer.autotuner._collect_metadata", lambda: {"test": "op-buckets-v2"}
    )
    _fresh_process()
    yield tmp_path / "root"
    _fresh_process()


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


def _choose(op, m, config=CONFIG, k=4):
    runner = DummyRunner(valid_tactics=TACTICS)
    runner.op = op
    return AutoTuner.get().choose_one(op, [runner], config, [torch.empty((m, k))])[1]


def _sizes(profiled, op, start=0):
    return sorted(set(profiled.get(op, [])[start:]))


def _bucket_file(root):
    files = list(root.glob("v2/*/tuning_buckets.json"))
    assert len(files) == 1, files
    return json.loads(files[0].read_text())["ops"]


def _entry_names(root):
    return sorted(p.name for p in root.glob("v2/*/entries/*.json"))


def _tune_bf16_and_moe(root, nested):
    buckets = {"bf16_gemm": BUCKETS}
    if nested:
        with (
            autotune_v2(cache_root=root),
            autotune(True, tuning_buckets=buckets, round_up=True),
        ):
            _choose("bf16_gemm", 32)
            _choose("moe", 32)
    else:
        with autotune_v2(cache_root=root, tuning_buckets=buckets, round_up=True):
            _choose("bf16_gemm", 32)
            _choose("moe", 32)


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
def test_named_op_tuned_at_listed_sizes(root, profiled, nested):
    """BF16 is profiled at the listed M and its winners are keyed by them; the
    other op keeps its own sizes and mapping; only the named op is recorded."""
    tuner = AutoTuner.get()
    _tune_bf16_and_moe(root, nested)
    assert _sizes(profiled, "bf16_gemm") == list(BUCKETS)
    assert _sizes(profiled, "moe") == [8, 16, 32, 64]
    assert _bucket_file(root) == {
        "bf16_gemm": {"buckets": list(BUCKETS), "round_up": True}
    }
    assert tuner._op_tuning_buckets == {}  # the v1 registry is untouched
    # Bare serving from the attached store: the tuned mapping, not the op's.
    for m, tactic in ((20, 3), (24, 3), (9, 2), (5, 1), (40, -1)):
        assert _choose("bf16_gemm", m) == tactic, m
    assert _choose("moe", 20) == 4  # moe's own mapping: 20 -> 32


def test_direct_and_nested_forms_agree(tmp_path, root, profiled):
    """autotune_v2(tuning_buckets=...) and autotune(tuning_buckets=...) inside
    autotune_v2() profile, publish and record the same."""
    results = []
    for nested, where in ((False, tmp_path / "a"), (True, tmp_path / "b")):
        _fresh_process()
        profiled.clear()
        _tune_bf16_and_moe(where, nested)
        results.append(
            (
                {op: sorted(m) for op, m in profiled.items()},
                _entry_names(where),
                _bucket_file(where),
                [_choose("bf16_gemm", m) for m in (5, 9, 20, 24, 40)],
            )
        )
    assert results[0] == results[1]


def test_replay_in_a_new_process_restores_winners_and_buckets(root, profiled):
    """A new process attaching with mode="replay" (no buckets passed) maps
    sizes as the tuning did, inside the context and after it, without
    profiling; round_up is restored per op."""
    _tune_bf16_and_moe(root, nested=False)
    with autotune_v2(
        cache_root=root, tuning_buckets={"floor_op": BUCKETS}, round_up=False
    ):
        _choose("floor_op", 32)
    calls = sum(len(v) for v in profiled.values())

    tuner = _fresh_process()
    with autotune_v2(mode="replay", cache_root=root):
        assert _choose("bf16_gemm", 20) == 3
    expected = {
        "bf16_gemm": ((20, 3), (9, 2), (32, 4), (40, -1)),
        "floor_op": ((20, 2), (31, 3), (5, 1)),  # floor: 16, 24; below: 8
    }
    for op, cases in expected.items():
        for m, tactic in cases:
            assert _choose(op, m) == tactic, (op, m)
    assert _choose("bf16_gemm_pdl", 20) == -1  # covered mapping, never tuned
    assert _choose("moe", 20) == 4
    assert sum(len(v) for v in profiled.values()) == calls
    assert tuner._op_tuning_buckets == {}


def test_runner_mapping_matches_the_lookup_including_pdl(root, profiled):
    """The mapping internal runners get (get_effective_map_to_tuning_buckets,
    _effective_cache_m) is the lookup's, for bf16_gemm_pdl too, after a
    replay attach; a PDL override and nested precedence hold under v2."""
    from flashinfer.gemm.gemm_base import (
        _BF16_GEMM_SM100_TUNING_CONFIG,
        _bf16_gemm_op,
        _effective_cache_m,
    )

    with autotune_v2(cache_root=root, tuning_buckets={"bf16_gemm": BUCKETS}):
        pass  # nothing tuned yet: nothing recorded
    assert not list(root.glob("v2/*/tuning_buckets.json"))
    with autotune_v2(
        cache_root=root, tuning_buckets={"bf16_gemm": BUCKETS}, round_up=True
    ):
        _choose("bf16_gemm_pdl", 32)
    tuner = _fresh_process()
    with autotune_v2(mode="replay", cache_root=root):
        pass
    bf16 = _BF16_GEMM_SM100_TUNING_CONFIG
    for op in ("bf16_gemm", "bf16_gemm_pdl"):
        lookup = tuner._effective_tuning_config(op, bf16).dynamic_tensor_specs[0]
        runner = tuner.get_effective_map_to_tuning_buckets(bf16, custom_op=op)
        assert [runner(m) for m in (5, 20, 24)] == [8, 24, 24]
        assert [lookup.map_to_tuning_buckets(m) for m in (5, 20, 24)] == [8, 24, 24]
    assert _effective_cache_m(bf16, 20, custom_op=_bf16_gemm_op(True)) == 24
    # A PDL-only override applies to the PDL op only.
    with autotune(False, tuning_buckets={"bf16_gemm_pdl": (8, 16)}, round_up=True):
        assert _effective_cache_m(bf16, 12, custom_op="bf16_gemm_pdl") == 16
        assert _effective_cache_m(bf16, 12, custom_op="bf16_gemm") == 16  # stored
        assert _effective_cache_m(bf16, 20, custom_op="bf16_gemm") == 24
        # An inner "bf16_gemm" entry replaces the outer PDL entry.
        with autotune(False, tuning_buckets={"bf16_gemm": (8, 12)}, round_up=True):
            assert _effective_cache_m(bf16, 10, custom_op="bf16_gemm_pdl") == 12
        assert _effective_cache_m(bf16, 10, custom_op="bf16_gemm_pdl") == 16


def test_buckets_stay_with_their_cache(tmp_path, root, profiled, monkeypatch):
    """Buckets belong to the store or measurement policy they were tuned in:
    another root, another policy, a context scope and memory-only tuning each
    keep their own; memory-only tuning touches no disk; reload re-reads the
    store."""
    _tune_bf16_and_moe(root, nested=False)  # ambient: root, BUCKETS
    tuner = AutoTuner.get()
    own = tuner.get_effective_map_to_tuning_buckets
    other = tmp_path / "other"
    with autotune_v2(mode="replay", cache_root=other, cache_scope="context"):
        assert own(CONFIG, custom_op="bf16_gemm")(20) == 32
    with autotune_v2(
        mode="replay",
        cache_root=root,
        cache_scope="context",
        measurement_policy=MeasurementPolicy(execution_mode="eager"),
    ):
        assert own(CONFIG, custom_op="bf16_gemm")(20) == 32

    # A context-scoped store keeps its buckets to itself.
    scoped = tmp_path / "scoped"
    with autotune_v2(
        cache_root=scoped,
        cache_scope="context",
        tuning_buckets={"bf16_gemm": (8, 12)},
        round_up=True,
    ):
        _choose("bf16_gemm", 12)
        assert own(CONFIG, custom_op="bf16_gemm")(10) == 12
    assert own(CONFIG, custom_op="bf16_gemm")(10) == 16  # the ambient root's
    with autotune_v2(mode="replay", cache_root=scoped, cache_scope="context"):
        assert own(CONFIG, custom_op="bf16_gemm")(10) == 12

    # Memory-only tuning under a policy: no disk access, own buckets.
    def no_disk(*args, **kwargs):
        raise AssertionError("disk access with persistent_cache=False")

    policy = MeasurementPolicy(cold_l2=True)
    with monkeypatch.context() as mp:
        mp.setattr(ManagedAutotuneCache, "load_tuning_buckets", no_disk)
        mp.setattr(ManagedAutotuneCache, "update_tuning_buckets", no_disk)
        with autotune_v2(
            persistent_cache=False,
            measurement_policy=policy,
            tuning_buckets={"bf16_gemm": (8, 40)},
            round_up=True,
        ):
            _choose("bf16_gemm", 40)
            assert own(CONFIG, custom_op="bf16_gemm")(20) == 40
        with autotune_v2(persistent_cache=False, measurement_policy=policy):
            assert own(CONFIG, custom_op="bf16_gemm")(20) == 40
    assert own(CONFIG, custom_op="bf16_gemm")(20) == 24  # ambient again
    assert tuner._op_tuning_buckets == {}

    # Another writer extends the store's buckets; reload picks them up.
    store = tuner._managed_cache
    store.update_tuning_buckets("bf16_gemm", lambda old: ((*old[0], 48), old[1]))
    assert own(CONFIG, custom_op="bf16_gemm")(40) == 64  # memoized record
    autotune_v2_reload()
    assert own(CONFIG, custom_op="bf16_gemm")(40) == 48


@pytest.mark.parametrize(
    "gen", [(8, 16, 32, 64), lambda x: (8, 16, 32, 64)], ids=["static", "callable"]
)
def test_later_tuning_profiles_one_size_per_key(root, profiled, gen):
    """Stored buckets (24, 48) joined with the op's sizes: a new shape tuned
    without buckets profiles 24, 48 and 64 only, so the winners of M=8 and
    M=32 never take the keys 24 and 48; the first shape's winners stay."""
    config = _config(gen)
    with autotune_v2(
        cache_root=root, tuning_buckets={"bf16_gemm": (24, 48)}, round_up=True
    ):
        _choose("bf16_gemm", 48, config)
    assert _sizes(profiled, "bf16_gemm") == [24, 48]
    calls = len(profiled["bf16_gemm"])
    _fresh_process()
    with autotune_v2(cache_root=root):
        _choose("bf16_gemm", 48, config, k=8)
    assert _sizes(profiled, "bf16_gemm", calls) == [24, 48, 64]
    for k in (4, 8):
        for m, tactic in ((8, 3), (20, 3), (24, 3), (32, 0), (40, 0), (48, 0)):
            assert _choose("bf16_gemm", m, config, k=k) == tactic, (k, m)
    assert _bucket_file(root)["bf16_gemm"] == {"buckets": [24, 48], "round_up": True}


def test_conflicting_buckets_raise_and_write_nothing(root, profiled):
    """Buckets that would move a store's winners raise in a new process (the
    store's record is read first) and when another writer recorded other
    buckets after this process attached; extensions merge."""
    _tune_bf16_and_moe(root, nested=False)
    saved = _bucket_file(root)
    _fresh_process()
    for buckets, round_up in (((8, 20), True), (BUCKETS, False)):
        with (
            pytest.raises(ValueError, match="already tuned in the managed cache"),
            autotune_v2(
                cache_root=root,
                tuning_buckets={"bf16_gemm": buckets},
                round_up=round_up,
            ),
        ):
            _choose("bf16_gemm", 32)
        assert _bucket_file(root) == saved

    # Another writer records "late_op" after this process read the store.
    tuner = _fresh_process()
    with autotune_v2(mode="replay", cache_root=root):
        assert (
            tuner.get_effective_map_to_tuning_buckets(CONFIG, custom_op="late_op")(20)
            == 32
        )
    tuner._managed_cache.update_tuning_buckets("late_op", lambda old: ((8, 16), False))
    with (
        pytest.raises(ValueError, match="already tuned in the managed cache"),
        autotune_v2(
            cache_root=root, tuning_buckets={"late_op": (8, 24)}, round_up=True
        ),
    ):
        _choose("late_op", 24)
    assert _bucket_file(root)["late_op"] == {"buckets": [8, 16], "round_up": False}

    with autotune_v2(
        cache_root=root, tuning_buckets={"bf16_gemm": (32, 48)}, round_up=True
    ):
        _choose("bf16_gemm", 48)
    assert _bucket_file(root)["bf16_gemm"]["buckets"] == [*BUCKETS, 48]


def test_tuple_buckets_under_v2_are_not_recorded(root, profiled):
    """The tuple form keeps the upstream v2 handling and records nothing."""
    with autotune_v2(cache_root=root, tuning_buckets=(8, 12, 16, 24), round_up=True):
        _choose("v2_op", 24)
    assert _sizes(profiled, "v2_op") == [8, 16, 24]  # one listed size per key
    assert not list(root.glob("v2/*/tuning_buckets.json"))
    assert all(not r for r in AutoTuner.get()._op_tuning_bucket_partitions.values())


def test_joined_buckets_in_and_after_the_context(root, profiled):
    """(8, 16) on one shape, then (8, 24) on another: the store records
    (8, 16, 24) and the second shape is profiled, looked up and mapped for
    runners with it in the context, after it and after a replay attach in a
    new process (no profiling); a subset of the record does the same."""
    with autotune_v2(
        cache_root=root, tuning_buckets={"bf16_gemm": (8, 16)}, round_up=True
    ):
        _choose("bf16_gemm", 16)
    cases = ((5, 1), (12, 2), (16, 2), (20, 3), (24, 3))
    tuner = AutoTuner.get()
    for k, buckets in ((8, (8, 24)), (16, (16,))):
        calls = len(profiled["bf16_gemm"])
        with autotune_v2(
            cache_root=root, tuning_buckets={"bf16_gemm": buckets}, round_up=True
        ):
            _choose("bf16_gemm", 24, k=k)
            assert _sizes(profiled, "bf16_gemm", calls) == [8, 16, 24], k
            mapper = tuner.get_effective_map_to_tuning_buckets(
                CONFIG, custom_op="bf16_gemm_pdl"
            )
            assert [mapper(m) for m in (12, 20)] == [16, 24]
            for m, tactic in cases:
                assert _choose("bf16_gemm", m, k=k) == tactic, (k, m)
        for m, tactic in cases:
            assert _choose("bf16_gemm", m, k=k) == tactic, (k, m)
    assert _bucket_file(root) == {
        "bf16_gemm": {"buckets": [8, 16, 24], "round_up": True}
    }

    _fresh_process()
    calls = len(profiled["bf16_gemm"])
    with autotune_v2(mode="replay", cache_root=root):
        for k in (8, 16):
            for m, tactic in cases:
                assert _choose("bf16_gemm", m, k=k) == tactic, (k, m)
    for k in (8, 16):
        for m, tactic in cases:
            assert _choose("bf16_gemm", m, k=k) == tactic, (k, m)
    assert [_choose("bf16_gemm", m) for m in (5, 12, 16)] == [1, 2, 2]
    assert len(profiled["bf16_gemm"]) == calls
