"""CPU tests for MeasurementPolicy interleaved multi-round measurement (RFC #3920 §6)."""

import json
import sys

import pytest
import torch

from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2
from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig, autotune
from flashinfer.autotuner import autotuner as autotuner_mod
from flashinfer.fused_moe.da_tuner import FactorizedTactic, FactorizedTacticSpace
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification import (
    tuning_protocol as retained_proto,
)
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources import (
    tuning_protocol as blackwell_proto,
)
from flashinfer.moe_ep.shims.sm107.cutedsl_megamoe import (
    tuning_protocol as rubin_proto,
)
from tests.autotuner.distributed_utils import run_rank_workers

pytestmark = pytest.mark.cpu_only

_INPUTS = [torch.zeros(8, 16)]
_CFG = TuningConfig()
_R3_MIN = MeasurementPolicy(rounds=3, reducer="min")
_R3_MED = MeasurementPolicy(rounds=3, reducer="median")


class _MockRunner(TunableRunner):
    def __init__(self, tactics, *, ranked=None, on_prep=None):
        self.tactics = list(tactics)
        self.ranked = None if ranked is None else list(ranked)
        self._on_prep = on_prep

    def get_valid_tactics(self, inputs, profile):
        return list(self.tactics)

    def rank_tactics_heuristic(self, inputs, profile, tactics):
        return None if self.ranked is None else [t for t in self.ranked if t in tactics]

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        if do_preparation and self._on_prep is not None:
            self._on_prep(self)
        return inputs[0]


class _AltRunner(_MockRunner):
    pass


class _FactorizedRunner(TunableRunner):
    def get_valid_tactics(self, inputs, profile):
        return [(8, i) for i in range(9)]

    def get_factorized_tactic_space(self, inputs):
        return FactorizedTacticSpace(
            [FactorizedTactic((8, i), 8, i // 3, i % 3) for i in range(9)],
            {8: (8, 0)},
        )

    def forward(self, inputs, tactic=-1, **kwargs):
        return inputs[0]


@pytest.fixture
def tuner_env(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
    monkeypatch.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("FLASHINFER_AUTOTUNE_MAX_CANDIDATES", raising=False)
    monkeypatch.delenv("FLASHINFER_TACTIC_OVERRIDES", raising=False)
    fake_meta = lambda: {"gpu": "TestGPU", "flashinfer_version": "0.0.test"}
    monkeypatch.setattr("flashinfer.autotuner.autotuner._collect_metadata", fake_meta)
    monkeypatch.setattr("flashinfer.tactics_blocklist._collect_metadata", fake_meta)
    return _fresh_tuner(monkeypatch), tmp_path / "cache"


def _fresh_tuner(monkeypatch) -> AutoTuner:
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    return tuner


def _run_choose(
    monkeypatch, op, runners, profile_fn, policy=_R3_MIN, *, cfg=_CFG, **v2_kw
):
    tuner = _fresh_tuner(monkeypatch)
    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile_fn)
    with autotune_v2(persistent_cache=False, measurement_policy=policy, **v2_kw):
        winner, tactic = tuner.choose_one(op, runners, cfg, _INPUTS)
        key = AutoTuner._get_cache_key(op, winner, ((8, 16),), cfg)
        sel = tuner._profiling_cache_selections.get(
            (tuner._winner_cache_identity(), key)
        )
    return tuner, winner, tactic, sel


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"rounds": 0}, "rounds"),
        ({"rounds": -1}, "rounds"),
        ({"rounds": True}, "rounds"),
        ({"rounds": False}, "rounds"),
        ({"rounds": 1.5}, "rounds"),
        ({"rounds": "3"}, "rounds"),
        ({"rounds": None}, "rounds"),
        ({"reducer": "mean"}, "reducer"),
        ({"reducer": "max"}, "reducer"),
        ({"reducer": None}, "reducer"),
        ({"rounds": 1, "reducer": "min"}, "requires rounds > 1"),
        ({"reducer": "min"}, "requires rounds > 1"),
    ],
)
def test_measurement_policy_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MeasurementPolicy(**kwargs)


def test_manifest_invariance_isolation_and_protocol_roundtrip(tuner_env, monkeypatch):
    tuner, root = tuner_env
    assert MeasurementPolicy().manifest_fields() == {}
    assert MeasurementPolicy(rounds=1, reducer="median").manifest_fields() == {}
    assert _R3_MED.manifest_fields() == {
        "measure_rounds": "3",
        "measure_reducer": "median",
    }
    assert _R3_MIN.manifest_fields() == {
        "measure_rounds": "3",
        "measure_reducer": "min",
    }

    runner, calls = _MockRunner([0, 1]), []
    prof = lambda self, r, x, t, c, **kw: (
        calls.append(t) or {0: 2.0, 1: 1.0}.get(t, 5.0)
    )
    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", prof)

    with autotune_v2(cache_root=root):
        assert tuner.choose_one("m_op", [runner], _CFG, _INPUTS)[1] == 1
    assert len(list((root / "v2").iterdir())) == 1

    # Explicit default MeasurementPolicy() hits the exact same store (0 profiling).
    tuner = _fresh_tuner(monkeypatch)
    calls.clear()
    with autotune_v2(
        mode="replay", cache_root=root, measurement_policy=MeasurementPolicy()
    ):
        assert tuner.choose_one("m_op", [runner], _CFG, _INPUTS)[1] == 1
    assert calls == []

    for pol in (_R3_MED, _R3_MIN):
        tuner = _fresh_tuner(monkeypatch)
        calls.clear()
        with autotune_v2(cache_root=root, measurement_policy=pol):
            assert tuner.choose_one("m_op", [runner], _CFG, _INPUTS)[1] == 1
            pid = tuner.protocol_context("test.proto").cache_identity
        assert len(calls) == 9
        ctx = tuner.protocol_context("test.proto")
        assert ctx.cache_identity == pid and ctx.measurement_policy == pol

    manifests = [json.loads(p.read_text()) for p in root.glob("v2/*/manifest.json")]
    assert {(m.get("measure_rounds"), m.get("measure_reducer")) for m in manifests} == {
        (None, None),
        ("3", "median"),
        ("3", "min"),
    }


@pytest.mark.parametrize("proto", [retained_proto, blackwell_proto, rubin_proto])
def test_moe_ep_protocols_reject_multi_round_policy(tuner_env, proto):
    tuner, _ = tuner_env
    with autotune_v2(persistent_cache=False, measurement_policy=MeasurementPolicy()):
        proto.validate_context(tuner.protocol_context(proto.NAMESPACE))
    with (
        autotune_v2(persistent_cache=False, measurement_policy=_R3_MIN),
        pytest.raises(NotImplementedError, match="multi-round"),
    ):
        proto.validate_context(tuner.protocol_context(proto.NAMESPACE))
    with autotune_v2(
        persistent_cache=False, measurement_policy=_R3_MIN, skip_ops={proto.NAMESPACE}
    ):
        proto.validate_context(tuner.protocol_context(proto.NAMESPACE))


def test_rotation_order_upfront_prep_and_single_round_parity(tuner_env, monkeypatch):
    events: list[tuple[str, str, int]] = []
    r_a = _MockRunner([0, 1], on_prep=lambda r: events.append(("prep", "A", -1)))
    r_b = _AltRunner([10, 11], on_prep=lambda r: events.append(("prep", "B", -1)))

    def _prof(self, r, x, t, c, **kw):
        lbl = "A" if r is r_a else "B"
        events.append(("prof", lbl, t))
        return 1.0 if (lbl, t) == ("B", 11) else 2.0

    _, winner, tac, sel = _run_choose(monkeypatch, "rot_op", [r_a, r_b], _prof, _R3_MIN)
    assert (winner, tac) == (r_b, 11)
    assert events[:2] == [("prep", "A", -1), ("prep", "B", -1)]
    base = [("A", -1), ("A", 0), ("A", 1), ("B", 10), ("B", 11)]
    expected_rot = [*base, *base[1:], *base[:1], *base[2:], *base[:2]]
    assert [(lbl, t) for k, lbl, t in events[2:] if k == "prof"] == expected_rot
    assert sel["rounds"] == 3 and sel["reducer"] == "min" and sel["candidates"] == 5

    # rounds=1 preserves runner-by-runner prepare->profile and 4-key selection schema.
    events.clear()
    r_a = _MockRunner([0], on_prep=lambda r: events.append(("prep", "A", -1)))
    r_b = _AltRunner([10], on_prep=lambda r: events.append(("prep", "B", -1)))
    _, _, _, sel1 = _run_choose(
        monkeypatch, "s1", [r_a, r_b], _prof, MeasurementPolicy()
    )
    assert events == [
        ("prep", "A", -1),
        ("prof", "A", -1),
        ("prof", "A", 0),
        ("prep", "B", -1),
        ("prof", "B", 10),
    ]
    assert "rounds" not in sel1 and "reducer" not in sel1


def test_drift_and_bimodal_jitter_recovery(tuner_env, monkeypatch):
    base_ms = {-1: 0.050, 0: 0.0090, 1: 0.0100}

    def run_drift(pol):
        idx = 0

        def _prof(self, r, x, t, c, **kw):
            nonlocal idx
            d = max(0.0, 0.0040 - 0.0020 * idx)
            idx += 1
            return base_ms[t] + d

        return _run_choose(monkeypatch, "drift", [_MockRunner([0, 1])], _prof, pol)[2]

    assert run_drift(MeasurementPolicy(rounds=1)) == 1
    assert run_drift(_R3_MED) == 0 and run_drift(_R3_MIN) == 0

    def run_jitter(pol, b_seq):
        seq = {-1: [0.030] * 3, 0: [0.015] * 3, 1: list(b_seq)}
        p = lambda self, r, x, t, c, **kw: seq[t].pop(0)
        return _run_choose(monkeypatch, "jitter", [_MockRunner([0, 1])], p, pol)[2]

    assert run_jitter(MeasurementPolicy(rounds=1), [0.050, 0.010, 0.010]) == 0
    assert run_jitter(_R3_MIN, [0.050, 0.010, 0.010]) == 1
    assert run_jitter(_R3_MED, [0.050, 0.050, 0.010]) == 0
    assert run_jitter(_R3_MIN, [0.050, 0.050, 0.010]) == 1


def test_near_tie_confirmation_uses_policy_reducer_and_enum_tie_break(
    tuner_env, monkeypatch
):
    r_a, r_b = _MockRunner([0, 1]), _AltRunner([2])
    flat = lambda self, r, x, t, c, **kw: 10.0 if t == -1 else 1.0
    _, w, tac, _ = _run_choose(monkeypatch, "tie", [r_a, r_b], flat, _R3_MIN)
    assert (w, tac) == (r_a, 0)

    # Tactic 0 (1.04) is within 5% of fastest 1 (1.00); during confirmation 1 spikes
    # [2.00, 1.00] while 0 runs [1.10, 1.10]. fmean keeps 0; reducer="min" keeps 1.
    def run_settle(pol):
        t = _fresh_tuner(monkeypatch)
        n = pol.rounds
        seq = {-1: [10.0] * n, 0: [1.04] * n + [1.10, 1.10], 1: [1.00] * n + [2.0, 1.0]}
        p = lambda self, r, x, tac, c, **kw: seq[tac].pop(0)
        monkeypatch.setattr(AutoTuner, "_profile_single_kernel", p)
        with (
            autotune_v2(persistent_cache=False, measurement_policy=pol),
            autotune(True, tie_tolerance=0.05),
        ):
            return t.choose_one("settle", [_MockRunner([0, 1])], _CFG, _INPUTS)[1]

    assert run_settle(MeasurementPolicy(rounds=1)) == 0
    assert run_settle(MeasurementPolicy(rounds=2, reducer="min")) == 1


def test_failures_oom_and_sticky_cuda_across_rounds(tuner_env, monkeypatch):
    calls, t1_seen = [], 0

    def _fail(self, r, x, t, c, **kw):
        nonlocal t1_seen
        calls.append(t)
        if t == 0:
            raise RuntimeError("bad 0")
        if t == 1:
            t1_seen += 1
            if t1_seen == 1:
                return 0.1
            raise RuntimeError("round-1 fail")
        return 2.0 if t == 2 else 5.0

    tuner, _, tac, _ = _run_choose(
        monkeypatch, "fail_op", [_MockRunner([0, 1, 2])], _fail
    )
    assert tac == 2 and [calls.count(k) for k in (0, 1, 2, -1)] == [1, 2, 3, 3]
    assert tuner.stats.failed_tactics["fail_op::_MockRunner"] == {0, 1}

    # Single-process OOM falls back immediately; sticky CUDA error propagates.
    calls.clear()
    runner = _MockRunner([0, 1])

    def _raise_on_0(exc):
        def _p(self, r, x, t, c, **kw):
            calls.append(t)
            if t == 0:
                raise exc
            return 1.0

        return _p

    _, w, tac, _ = _run_choose(
        monkeypatch, "oom", [runner], _raise_on_0(torch.cuda.OutOfMemoryError("OOM"))
    )
    assert (w, tac) == (runner, -1) and calls == [-1, 0]

    calls.clear()
    monkeypatch.setattr(
        autotuner_mod,
        "_sticky_cuda_error",
        lambda: RuntimeError("CUDA error: illegal memory access"),
    )
    with pytest.raises(autotuner_mod._StickyCudaError, match="illegal memory access"):
        _run_choose(monkeypatch, "sticky", [runner], _raise_on_0(RuntimeError("ima")))
    assert calls == [-1, 0]


def test_interactions_budget_overrides_early_stop_moe_and_rank_tactics(
    tuner_env, monkeypatch
):
    runner = _MockRunner(list(range(20)), ranked=list(range(19, -1, -1)))
    calls: list[object] = []
    p_id = lambda self, r, x, t, c, **kw: (
        calls.append(t) or (100.0 if t == -1 else float(t))
    )

    # 1. max_candidates + rounds=3; 2. tactic_overrides short-circuits.
    _, _, tac, _ = _run_choose(monkeypatch, "budget", [runner], p_id, max_candidates=3)
    assert tac == 17 and sorted(set(calls)) == [-1, 17, 18, 19] and len(calls) == 12

    calls.clear()
    ovr = {
        "_metadata": {"gpu": "TestGPU"},
        "overrides": [{"op": "ovr", "runner": "_MockRunner", "tactic": 5}],
    }
    _, _, tac, _ = _run_choose(monkeypatch, "ovr", [runner], p_id, tactic_overrides=ovr)
    assert tac == 5 and calls == []

    # 3. early_stop_ratio resets per round and ignores NaN timings.
    seen_stop, step = [], 0

    def _es(self, r, x, t, c, *, stop_above=float("inf"), **kw):
        nonlocal step
        seen_stop.append(stop_above)
        rnd, step = step // 3, step + 1
        if rnd == 0 and t == -1:
            return float("nan")
        return (1.0 if rnd == 0 else 2.0) + 0.1 * max(t, 0)

    _run_choose(
        monkeypatch,
        "es",
        [_MockRunner([0, 1])],
        _es,
        MeasurementPolicy(rounds=2, reducer="median"),
        cfg=TuningConfig(early_stop_ratio=1.1),
    )
    assert seen_stop[:2] == [float("inf"), float("inf")]
    assert seen_stop[3] == float("inf") and seen_stop[4] == pytest.approx(2.0 * 1.1)

    # 4. Factorized MoE discovers subset on round 0 and interleaves on rounds 1..2.
    calls.clear()
    tuner = _fresh_tuner(monkeypatch)
    p_moe = lambda self, r, x, t, c, **kw: (
        calls.append(t) or (100.0 if t == -1 else float(1 + t[1] // 3 + t[1] % 3))
    )
    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", p_moe)
    with (
        autotune_v2(persistent_cache=False, measurement_policy=_R3_MIN),
        autotune(True, moe_search_strategy="factorized"),
    ):
        assert tuner.choose_one("moe", [_FactorizedRunner()], _CFG, _INPUTS)[1] == (
            8,
            0,
        )
    uniq = set(calls)
    assert -1 in uniq and len(uniq) < 10 and all(calls.count(t) == 3 for t in uniq)

    # 5. rank_tactics(k=2) interleaves rounds, skips failures, stamps metadata.
    calls.clear()
    tuner = _fresh_tuner(monkeypatch)
    r_seq = {1: [0.015] * 3, 2: [0.050, 0.010, 0.010], 3: [0.025] * 3}

    def _rank_prof(self, r, x, t, c, **kw):
        calls.append(t)
        if t == 0:
            raise RuntimeError("bad")
        return r_seq[t].pop(0)

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", _rank_prof)
    r_rank = _MockRunner([0, 1, 2, 3])
    with autotune_v2(persistent_cache=False, measurement_policy=_R3_MIN):
        assert tuner.rank_tactics("rk", [r_rank], _CFG, _INPUTS, k=2) == [2, 1]
        key = AutoTuner._get_cache_key("rk", r_rank, ((8, 16),), _CFG)
        sel = tuner._profiling_cache_selections[(tuner._winner_cache_identity(), key)]
    assert [calls.count(k) for k in (0, 1, 2, 3)] == [1, 3, 3, 3]
    assert sel["rounds"] == 3 and sel["reducer"] == "min"


_DIST_WORKER_SRC = r"""
import datetime, os
from pathlib import Path
import torch, torch.distributed as dist
from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2
from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig, set_autotune_process_group
from flashinfer.autotuner.autotuner import _TuningGroupError

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
case, root = os.environ["DIST_CASE"], Path(os.environ["CASE_ROOT"])

class Runner(TunableRunner):
    def get_valid_tactics(self, inputs, profile): return [0, 1, 2]
    def forward(self, inputs, tactic=-1): return inputs[0]

calls = []
def profile(self, runner, inputs, tactic, tuning_config, **kwargs):
    calls.append(tactic)
    rnd = calls.count(tactic) - 1
    if tactic == 0 and rank == 0:
        t = torch.tensor([float("inf")], dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        raise torch.cuda.OutOfMemoryError("rank 0 OOM")
    local = (0.080 if (rnd == 0 and rank == 1) else 0.010) if tactic == 2 else (0.020 if tactic == 1 else 0.050)
    t = torch.tensor([local], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.item() / world

AutoTuner._profile_single_kernel = profile
torch.cuda.is_current_stream_capturing = lambda: False
torch.cuda.empty_cache = lambda: None
dist.init_process_group("gloo", init_method="file://" + str(root / "rendezvous"),
                        rank=rank, world_size=world, timeout=datetime.timedelta(seconds=30))
try:
    set_autotune_process_group(dist.group.WORLD)
    tuner, runner, inputs = AutoTuner.get(), Runner(), [torch.zeros(8, 8)]
    if case == "agree_oom":
        with autotune_v2(persistent_cache=False, measurement_policy=MeasurementPolicy(rounds=3, reducer="min")):
            _, tac = tuner.choose_one("dist_op", [runner], TuningConfig(), inputs)
        assert tac == 2 and calls.count(0) == 1 and calls.count(1) == calls.count(2) == calls.count(-1) == 3
    else:
        pol = (MeasurementPolicy(rounds=3 if rank == 0 else 1) if case == "mismatch_rounds"
               else MeasurementPolicy(rounds=3, reducer="min" if rank == 0 else "median"))
        raised = False
        try:
            with autotune_v2(persistent_cache=False, measurement_policy=pol):
                if case == "mismatch_rank_tactics":
                    tuner.rank_tactics("dist_rank_op", [runner], TuningConfig(), inputs, k=2)
                else:
                    tuner.choose_one("dist_mis_op", [runner], TuningConfig(), inputs)
        except _TuningGroupError:
            raised = True
        assert raised and calls == [], (rank, case, raised, calls)
    print("dist interleaved OK", rank, case, flush=True)
finally:
    set_autotune_process_group(None)
    dist.destroy_process_group()
"""


@pytest.mark.parametrize(
    "case",
    ["agree_oom", "mismatch_rounds", "mismatch_reducer", "mismatch_rank_tactics"],
)
def test_distributed_interleaved_agreement_oom_and_mismatch_guards(tmp_path, case):
    outputs, diagnostic = run_rank_workers(
        tmp_path,
        [[sys.executable, "-c", _DIST_WORKER_SRC]] * 2,
        timeout=60,
        DIST_CASE=case,
        CASE_ROOT=str(tmp_path),
    )
    assert all("dist interleaved OK" in out for out in outputs), diagnostic
