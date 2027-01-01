# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""PCIe workspace tuning with CPU stand-ins for IPC and kernel timing."""

import ast
import gc
import json
import logging
import os
import sys
import tempfile
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pytest
import torch
import torch.distributed as dist

from flashinfer import ReplayCoverage, autotune, autotune_v2, autotuner
from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2_reload
from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig, TuningResult
from flashinfer.comm import cuda_ipc
from flashinfer.comm import pcie_ipc_ar as ar
from flashinfer.comm import pcie_ipc_tuning as tuning
from tests.autotuner.distributed_utils import run_rank_workers

pytestmark = pytest.mark.cpu_only
Runner = tuning.PcieIpcAllReduceRunner
OP, NAME = tuning.PCIE_IPC_CUSTOM_OP, Runner.__name__
WIN, OTHER, TABLE = (1, 8, 256), (0, 32, 64), tuning.TABLE_TACTIC
CONFIG, SHAPE = tuning.tactic_to_config(WIN), (1, 4096)
SPEC, PLAN = (4, "rootcplx", 128, 4096), tuning.pcie_ipc_tuning_config((1,))
INPUT = torch.empty(SHAPE, dtype=torch.bfloat16)
covers = tuning.cache_covers_workspace
WORKER_DIR = os.getenv("FI_IPC_TEST_DIR")
TUNE_GROUP = "flashinfer.autotuner.autotuner._tune_process_group"


def fields(
    world=4, size=4096, memop=False, hops=0, batch=1, dtype=INPUT.dtype, hidden=4096
):
    extras = tuning.cache_key_extras(world, *SPEC[1:3], size, dtype, memop, hops)
    return OP, NAME, ((batch, hidden),), extras


KEY, POLICY = str(fields()), AutoTuner._profiling_policy(PLAN)


def write_json(path, obj):
    path.write_text(json.dumps(obj))


def read_tactic(path, key=KEY):
    return autotuner._json_to_tactic(json.loads(path.read_text())[key][1])


def no_resolve(ws):
    return patch.object(ws, "_resolve_tuned", side_effect=AssertionError)


@contextmanager
def logged_warnings(*messages, logger=ar.logger):
    with patch.object(logger, "warning") as warn:
        yield
    for message in messages:
        assert any(message in str(c.args[0]) for c in warn.call_args_list)


@contextmanager
def short_run_warning(rank=0):
    with patch.object(ar.logger, "warning") as warn:
        yield
    count = sum("not persisting" in c.args[0] for c in warn.call_args_list)
    assert count == (1 if rank == 0 else 0)


def scoped_v2(*, persist=True, root=None):
    return autotune_v2(
        "replay", persistent_cache=persist, cache_root=root, cache_scope="context"
    )


def attach(root=None, scope="process", policy=None):
    with autotune_v2(
        "replay", cache_root=root, cache_scope=scope, measurement_policy=policy
    ):
        return AutoTuner.get()._active_managed_store


def fresh(managed=False):
    AutoTuner._instance = AutoTuner()
    if managed:
        attach()
    return AutoTuner.get()


def build(cache=None, *, group=None, size=4096, **kwargs):
    group = group or dist.group.WORLD or object()
    ws = ar.PcieIpcAllReduceWorkspace(group, size, tune_cache=cache, **kwargs)
    ws.device = torch.device("cpu")
    return ws


def tune(ws, **kw):
    assert ws.tune([4096], tune_group=ws.group, **kw) == {(4096, 1): CONFIG}


class AliasRunner(TunableRunner):
    def __init__(self, group=None, tactics=(0,)):
        self.collective_ranks = group
        self.tactics = tactics

    def get_tactic_cache_key(self, inputs):
        return self.tactics

    def get_valid_tactics(self, inputs, profile):
        return list(self.tactics)

    def forward(self, inputs, tactic=-1):
        return inputs[0]


class BatchAliasRunner(AliasRunner):
    def can_batch_cache_lookups(self):
        return True


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.filterwarnings("error::RuntimeWarning")
class TestCache:
    @pytest.fixture(autouse=True)
    def init(self, monkeypatch, tmp_path, request):
        mp, self.root = monkeypatch, tmp_path
        mp.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path / "store"))
        mp.setenv("FLASHINFER_AUTOTUNE_DIR", str(tmp_path / "v1"))
        mp.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
        mp.delenv("FLASHINFER_TACTICS_BLOCKLIST", raising=False)
        mp.delenv("FLASHINFER_TACTIC_OVERRIDES", raising=False)
        for mod in ("flashinfer.autotuner", "flashinfer.autotuner.autotuner"):
            mp.setattr(f"{mod}._collect_metadata", lambda: {"gpu": "cpu"})
        mp.setattr(AutoTuner, "_instance", None)
        mp.setattr(TUNE_GROUP, None)
        mp.setattr(tuning, "_no_tune_group_warned", False)
        self.t, self.path = fresh(), Path(tuning.default_cache_path(4))
        self.file = tmp_path / "custom.json"
        self.module = Mock(memop_supported=Mock(return_value=False))
        topo = Mock(profile="rootcplx", reason="test", slow_hops=0)
        mp.setattr(ar, "resolve_pcie_ipc_profile", Mock(return_value=topo))
        mp.setattr(ar, "get_pcie_ipc_comm_module", lambda: self.module)
        mp.setattr(ar, "create_shared_buffer", Mock(return_value=[4096] * 4))
        mp.setattr(ar, "free_shared_buffer", Mock())
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr(torch.cuda, "current_device", lambda: 0)
        mp.setattr(torch.cuda, "synchronize", Mock())
        mp.setattr(Runner, "get_valid_tactics", lambda *a: [TABLE, WIN, OTHER])
        self.profile = Mock(side_effect=lambda r, i, t, *a, **k: 1 if t == WIN else 3)
        mp.setattr(AutoTuner, "_profile_single_kernel", self.profile)
        if WORKER_DIR and request.node.originalname == "test_gloo":
            return

        def gather(out, value, group):
            peer = dict(value, error=None)
            out[:] = [peer, value] + [peer] * (len(out) - 2)

        mp.setattr(dist, "all_gather_object", Mock(side_effect=gather))
        mp.setattr(
            dist,
            "get_world_size",
            lambda group: len(group) if isinstance(group, tuple) else 4,
        )
        mp.setattr(dist, "get_rank", Mock(return_value=0))
        mp.setattr(dist, "all_reduce", Mock())
        mp.setattr(dist, "barrier", Mock())
        mp.setattr(dist.distributed_c10d, "_get_object_coll_device", lambda g: "cpu")

    def replay(self, ws):
        assert ws._tuned_configs_loaded and covers(*SPEC)
        assert ws.tuned_launch_config(INPUT) == CONFIG

    @pytest.mark.parametrize("mode", ["default", "custom", "off", "memory", "masked"])
    def test_existing_file(self, mode):
        path = self.file if mode == "custom" else self.path
        path.parent.mkdir(exist_ok=True)
        write_json(path, {KEY: [NAME, OTHER]})
        original = path.read_bytes(), path.stat().st_mtime_ns
        arg = {"default": str(path), "custom": path, "masked": None}.get(mode, False)
        managed = mode != "memory"
        t = fresh(managed)
        mask = autotune_v2("replay", persistent_cache=False)
        with mask if mode == "masked" else autotune(False):
            if mode == "masked":
                assert not t.disk_cache_enabled and not t.has_managed_store
            ws = build(arg)
            assert ws._tune_cache == (None if arg is False else str(path))
            assert not ws._tuned_configs_loaded and not t._file_configs
            cold = ws._cache_digest()
            tune(ws, cache=None if arg is False else path)
            assert cold != ws._cache_digest()
            self.replay(build(arg))
        assert (path.read_bytes(), path.stat().st_mtime_ns) == original
        if mode == "masked":
            assert t.has_managed_store and not t.get_served_configs(OP)
            assert not (self.root / "store").exists()
        elif fresh(managed).has_managed_store:
            self.replay(build(arg))
        else:
            assert not build(False)._tuned_configs_loaded
            tune(build(False), warmup=1, repeat=1)

    @pytest.mark.parametrize("managed", [True, False])
    @pytest.mark.parametrize("bad", [True, 0, 123, b"x.json"])
    def test_invalid_cache(self, managed, bad):
        fresh(managed)
        with pytest.raises(ValueError, match="validating arguments.*tune_cache"):
            build(bad)
        with pytest.raises(ValueError, match="starting a tuning run.*cache"):
            tune(build(), cache=bad)

    @pytest.mark.parametrize("arg", ["init", "tune", "warmup", "repeat"])
    def test_collective_errors(self, arg, monkeypatch):
        dist.get_rank.return_value = 1
        ws = None if arg == "init" else build()
        gather = dist.all_gather_object
        gather.reset_mock()
        bad = {"warmup": {"warmup": "10"}, "repeat": {"repeat": None}}
        if arg not in bad:
            self.file.write_text("{")
            monkeypatch.setenv("FLASHINFER_TACTICS_BLOCKLIST", str(self.file))
            AutoTuner._instance = None
        why = arg if arg in bad else "JSONDecodeError"
        stage = "starting a tuning run" if ws else "validating arguments"
        with pytest.raises(ValueError, match=f"failed while {stage}.*1: .*{why}"):
            tune(ws or build(), **bad.get(arg, {}))
        gather.assert_called_once()
        local = gather.call_args.args[1]
        assert local["cache" if ws else "tune_cache"] is None
        assert not local["managed_store"]

    @pytest.mark.parametrize("counts", [{"warmup": -1}, {"repeat": 0}])
    def test_range(self, counts):
        with pytest.raises(ValueError, match="nonnegative.*positive"):
            tune(build(), **counts)

    @pytest.mark.parametrize("custom", [False, True])
    @pytest.mark.parametrize("disk", [False, True])
    def test_legacy(self, custom, disk):
        arg = self.file if custom else None
        path = arg or self.path
        for rank in (1, 0):
            fresh()
            dist.get_rank.return_value = rank
            with scoped_v2(persist=disk):
                ws = build(arg)
            tune(ws)
            assert path.exists() == (rank == 0)
        assert json.loads(path.read_text())[KEY][:2] == [NAME, list(WIN)]
        digest = ws._cache_digest()
        fresh()
        new = build(arg)
        assert new._tune_cache_exists and new._cache_digest() == digest
        self.replay(new)

    def test_cache_override(self):
        tune(build(), cache=False)
        assert not self.path.exists()
        tune(build(False), cache=self.file)
        assert self.file.exists()

    @pytest.mark.parametrize("mode", ["off", "attached", "nested"])
    def test_outer(self, mode):
        t, nested, path = self.t, mode == "nested", self.file
        write_json(path, {KEY: [NAME, OTHER]} if nested else {})
        original = path.read_bytes(), path.stat().st_mtime_ns
        ws = build(False if mode == "off" else path)
        assert ws._tune_cache_exists == (mode != "off")
        store = attach() if mode == "attached" else None
        if nested:
            t.clear_cache()
        else:
            tune(ws)
        t.load_configs = Mock(side_effect=AssertionError)
        ctx = autotune_v2() if store else autotune(True)
        with ctx:
            assert autotuner.get_autotune_process_group() is None
            if nested:
                tune(ws, cache=False)
                assert t.get_served_configs(OP)[KEY] == (NAME, WIN)
            else:
                with logged_warnings("no matching", logger=tuning.logger):
                    self.replay(ws)
        assert (path.read_bytes(), path.stat().st_mtime_ns) == original
        assert not self.path.exists() and (not store or store._entry_path(KEY).exists())

    @pytest.mark.parametrize("managed", [False, True])
    @pytest.mark.parametrize("installed", [False, True])
    def test_outer_buckets(self, managed, installed):
        t = fresh(managed)
        ws = build(tune_batches=(1, 4))
        if installed:
            autotuner.set_autotune_process_group(ws.group)
        with autotune(True, tuning_buckets=(1, 2), round_up=True):
            tune(ws)
            assert t._override_tuning_buckets == (1, 2) and t._override_round_up
        assert self.profile.call_count == 3
        assert t.get_served_configs(OP) == {KEY: (NAME, WIN)}
        self.replay(build())

    @pytest.mark.parametrize("managed", [False, True])
    @pytest.mark.parametrize("buckets,batch", [((1, 2), 4), ((2, 4), 1)])
    def test_replay_buckets(self, managed, buckets, batch):
        opts = dict(size=4 * 4096, tune_batches=(1, 4))
        fresh(managed)
        with build(**opts) as ws:
            assert ws.tune([4096], tune_group=ws.group) == {
                (4096, 1): CONFIG,
                (4096, 4): CONFIG,
            }
        fresh(managed)
        with build(**opts) as warm, build(**opts) as cold:
            inp = torch.empty((batch, 4096), dtype=INPUT.dtype)
            assert warm.tuned_launch_config(inp) == CONFIG
            with (
                autotune(False, tuning_buckets=buckets, round_up=True),
                no_resolve(warm),
            ):
                assert warm.tuned_launch_config(inp) == CONFIG
                assert cold.tuned_launch_config(inp) == CONFIG
            with no_resolve(warm), no_resolve(cold):
                assert warm.tuned_launch_config(inp) == CONFIG
                assert cold.tuned_launch_config(inp) == CONFIG

    @pytest.mark.parametrize("disk", [False, True])
    def test_foreign_profile_replays(self, disk):
        ws = build(self.file if disk else False)
        tune(ws)
        if disk:
            ws.destroy()
            fresh()
            ws = build(self.file)
        with (
            autotune(
                True, tuning_buckets=(1, 2), round_up=True, cuda_graph_profile_replays=5
            ),
            logged_warnings("no matching", logger=tuning.logger),
        ):
            assert ws.tuned_launch_config(INPUT) == CONFIG
        with no_resolve(ws):
            assert ws.tuned_launch_config(INPUT) == CONFIG
        assert self.profile.call_count == 3

    @pytest.mark.parametrize("installed", [False, True])
    @pytest.mark.parametrize("stale", [False, True])
    def test_tune_profile_replays(self, installed, stale):
        if stale:
            write_json(self.file, {KEY: [NAME, OTHER, POLICY]})
            assert self.t.load_configs(str(self.file))
        ws = build(False, group=(0, 1, 2, 3))
        if installed:
            autotuner.set_autotune_process_group(ws.group)
        with autotune(True, cuda_graph_profile_replays=5):
            tune(ws)
        with no_resolve(ws):
            assert ws.tuned_launch_config(INPUT) == CONFIG
        assert self.profile.call_count == 3

    def test_outer_replay_buckets(self):
        shapes = [(1, 2048), (2, 2048)]
        with autotune(
            True, tuning_buckets=(2, 4), round_up=True, cuda_graph_profile_replays=5
        ):
            with build(self.file, tune_batches=(1,)) as ws:
                assert ws.tune([2048], tune_group=ws.group) == {(2048, 1): CONFIG}
            # Each file reload evicts earlier shapes, so prepare retries the first.
            replay = build(self.file, tune_batches=(1,))
            with logged_warnings("no matching", logger=tuning.logger):
                assert replay.prepare(shapes) == dict.fromkeys(shapes, CONFIG)
        with no_resolve(replay):
            assert replay.tuned_launch_config(INPUT[:, :2048]) == CONFIG
        assert self.profile.call_count == 3

    @pytest.mark.parametrize(
        "policy",
        [MeasurementPolicy(cold_l2=True), MeasurementPolicy(execution_mode="eager")],
        ids=["cold_l2", "eager"],
    )
    def test_tune_measurement_policy(self, policy):
        ws = build(False)
        with autotune_v2("tune", persistent_cache=False, measurement_policy=policy):
            tune(ws)
        with autotune_v2(
            "replay",
            persistent_cache=False,
            measurement_policy=policy,
            cache_scope="context",
            strict_replay=True,
        ) as report:
            with autotune(False, tuning_buckets=(2, 4), round_up=True):
                assert ws.tuned_launch_config(INPUT) == CONFIG
            with no_resolve(ws):
                assert ws.tuned_launch_config(INPUT) == CONFIG
        assert report.hits == 1
        record = report.records[0]
        assert record["requested_policy"] == record["stored_policy"]
        assert self.profile.call_count == 3

    @pytest.mark.parametrize("buckets", [None, (2,)])
    def test_prepare_profile_replays(self, buckets):
        ws = build(False, tune_batches=(1,))
        shapes = [(1, 2048), (2, 2048)]
        # Only the second shape finds a winner, forcing a retry of the first.
        self.profile.side_effect = [float("inf")] * 3 + [3, 1, 3]
        with (
            patch(TUNE_GROUP, ws.group),
            autotune(True, tuning_buckets=buckets, cuda_graph_profile_replays=5),
        ):
            assert ws.prepare(shapes) == dict.fromkeys(shapes, CONFIG)
        with no_resolve(ws):
            for shape in shapes:
                inp = torch.empty(shape, dtype=INPUT.dtype)
                assert ws.tuned_launch_config(inp) == CONFIG
        assert self.profile.call_count == 6

    def test_override_replay(self):
        ws = build(False)
        tune(ws)
        pin = {KEY: [NAME, OTHER]}
        with autotune(False, tactic_overrides=pin):
            assert ws.tuned_launch_config(INPUT) == tuning.tactic_to_config(OTHER)
            with no_resolve(ws):
                assert ws.tuned_launch_config(INPUT) == tuning.tactic_to_config(OTHER)
        assert ws.tuned_launch_config(INPUT) == CONFIG

    def test_managed_override(self):
        with autotune_v2(
            "replay", max_candidates=3, tactic_overrides={KEY: [NAME, WIN]}
        ):
            tune(build())
            self.profile.assert_not_called()
            assert not self.t.get_served_configs(OP)
        assert not list(self.root.rglob("*.json"))

    @pytest.mark.parametrize("mode", ["legacy", "managed", "outer"])
    def test_short_runs(self, mode):
        managed = mode != "legacy"
        fresh(managed)
        ws = build()
        if mode == "outer":
            autotuner.set_autotune_process_group(ws.group)
        ctx = autotune_v2() if mode == "outer" else autotune(False)
        with ctx, short_run_warning():
            tune(ws, warmup=2, repeat=5)
        self.replay(build())
        assert not list(self.root.rglob("*.json"))
        fresh(managed)
        assert not covers(*SPEC)

    @pytest.mark.parametrize("loaded", [False, True])
    def test_legacy_retry(self, loaded):
        outer = self.root / "outer.json"
        if loaded:
            write_json(self.file, {KEY: [NAME, OTHER, ["old"]]})
        ws = build(self.file, tune_batches=(1,))
        with autotune(True, cache=str(outer)), patch(TUNE_GROUP, ws.group):
            with short_run_warning():
                tune(ws, warmup=1, repeat=1)
            assert not self.t._dirty
            self.t.publish_namespaced_records("other", {"v": 1})
        self.replay(build(False))
        ws.tune([2048], tune_group=ws.group)
        self.t.save_configs(str(self.path))
        for path in (outer, self.file, self.path):
            if loaded:
                assert read_tactic(path) == OTHER
            else:
                assert KEY not in json.loads(path.read_text())
        self.profile.reset_mock()
        tune(ws)
        assert self.profile.called and read_tactic(self.file) == WIN
        assert not self.t._provisional_winners

    @pytest.mark.parametrize("group_load", [False, True])
    def test_provisional_preserves_saved(self, group_load):
        t, a = self.t, (0, 1, 2, 3)
        ws = build(self.file, group=a)
        tune(ws)
        write_json(self.root / "stale.json", {KEY: [NAME, OTHER, ["old"]]})
        assert t.load_configs(
            str(self.root / "stale.json"), group=a if group_load else None
        )
        # Full search requests a different policy and forces remeasurement.
        with (
            autotune(False, max_candidates=0),
            short_run_warning(),
        ):
            tune(ws, repeat=1)
        assert t._provisional_winners
        t.save_configs(str(self.file), group=a)
        assert read_tactic(self.file) == WIN

    def test_retry(self):
        store = attach()
        store.publish(KEY, NAME, list(OTHER))
        path = store._entry_path(KEY)
        old, ws = path.read_bytes(), build()
        with short_run_warning():
            tune(ws, repeat=1)
        assert path.read_bytes() == old
        self.replay(build())
        with autotune(False, skip_ops={OP}):
            ws.tune([4096], tune_group=ws.group)
        assert path.read_bytes() == old
        dist.all_gather_object.reset_mock()
        tune(ws)
        gathered = [c.args[1] for c in dist.all_gather_object.call_args_list]
        assert [v["digest"] for v in gathered if "digest" in v] == [ws._cache_digest()]
        assert store.lookup(KEY).tactic == list(WIN)
        assert json.loads(path.read_text())["tactic"] == list(WIN)

    def test_provisional(self):
        t, path, ws = self.t, attach()._entry_path(KEY), build()
        counts = t.warmup, t.repeat

        def fail(*a):
            assert t._v2_local.provisional is not None
            raise RuntimeError

        with patch.object(t, "choose_one", fail), pytest.raises(RuntimeError):
            tune(ws, repeat=1)
        assert t._v2_local.provisional is None and (t.warmup, t.repeat) == counts
        assert autotuner.get_autotune_process_group() is None
        with t._suppress_managed_publish(), ThreadPoolExecutor(1) as pool:
            tune(ws)
            ((key, win),) = t._winner_cache().items()
            publish = t._cache_profile_result
            pool.submit(publish, key, win[1], PLAN, win[0], {}).result()
            assert t._winner_cache()[key] is not win
        assert t._profiling_cache_policies[t._winner_cache_identity(), key] == POLICY
        tune(ws)
        assert path.exists()

    @pytest.mark.parametrize("memop,hops", [(False, 0), (True, 1)])
    def test_digest(self, memop, hops):
        self.module.memop_supported.return_value = memop
        digests = []
        for rank, order in enumerate(((1, 4), (4, 1))):
            dist.get_rank.return_value = rank
            store = attach(self.root / str(rank))
            digest = build(ce_slow_hops=hops)._cache_digest
            cold = digest()
            store.publish(str(("gemm", "Gemm", (), ())), "Gemm", 1)
            self.t.publish_protocol_record(OP, "other", [1], persist=True)
            heads = [(2, 4096, memop, hops), (4, 40960, memop, hops)]
            for args in heads + [(4, 4096, not memop, 0), (4, 4096, True, 10)]:
                store.publish(str(fields(*args)), NAME, list(WIN))
            assert not covers(*SPEC, memop, hops) and digest() == cold
            for b in order:
                key = fields(memop=memop, hops=hops, batch=b)
                store.publish(str(key), NAME, list(WIN), key_fields=key)
            assert covers(*SPEC, memop, hops) and digest() != cold
            digests.append(digest())
        assert digests[0] == digests[1]
        store.publish(str(key), NAME, list(OTHER), key_fields=key)
        assert digest() != digests[0]

    def test_missing_winner(self):
        path = attach()._entry_path(KEY)
        self.t.choose_one = Mock(return_value=(None, TABLE))
        missing = pytest.raises(ValueError, match="no managed winner")
        with logged_warnings("running seed"), missing:
            tune(build())
        assert not path.exists()

    def test_durability(self):
        t = self.t
        write_json(self.file, {KEY: [NAME, OTHER, POLICY]})
        assert t.load_configs(str(self.file))
        dist.get_rank.return_value = 1
        path, ws = attach()._entry_path(KEY), build()
        write = "flashinfer.autotune_cache._atomic_write_json"
        failure = pytest.raises(ValueError, match="1: .*managed")
        with patch(write, side_effect=OSError), failure:
            tune(ws)
        assert not path.exists() and t.get_served_configs(OP)[KEY] == (NAME, WIN)
        assert t._file_configs[KEY] == (NAME, OTHER)
        tune(ws)
        saved = json.loads(path.read_text())
        assert saved["tactic"] == list(WIN)
        path.unlink()
        t._managed_decoded.clear()
        tune(ws)
        assert json.loads(path.read_text()) == saved
        t.clear_cache()
        self.replay(build())

    def test_live(self):
        t, other = self.t, self.root / "second"
        token = t.get_served_cache_token(OP)
        pytest.raises(FileNotFoundError, t.load_configs, str(self.path))
        assert token != t.get_served_cache_token(OP)
        attach().publish(KEY, NAME, list(WIN))
        launch = build().tuned_launch_config
        assert launch(INPUT) == CONFIG
        with patch.object(torch.cuda, "is_current_stream_capturing", lambda: True):
            assert launch(INPUT) == CONFIG
        with ThreadPoolExecutor(1) as pool:
            token = t.get_served_cache_token(OP)
            pool.submit(attach, None, "context").result()
            assert token == t.get_served_cache_token(OP)
            pool.submit(attach).result()
            assert token == t.get_served_cache_token(OP)
            pool.submit(attach, other).result()
            assert token != t.get_served_cache_token(OP)
        attach()
        assert token == t.get_served_cache_token(OP)
        with autotune_v2("replay"):
            assert t.get_served_cache_token(OP) == token
        frames = set()
        for _ in range(2):
            for strict in (False, True):
                with autotune_v2(
                    "replay",
                    cache_scope="context",
                    replay_report=ReplayCoverage(),
                    strict_replay=strict,
                ):
                    frames.add(t.get_served_cache_token(OP)[-1])
            with scoped_v2(root=other):
                assert t.get_served_cache_token(OP) != token
                t._active_managed_store.publish(KEY, NAME, list(OTHER))
                assert launch(INPUT) == tuning.tactic_to_config(OTHER)
            assert t.get_served_cache_token(OP) == token and launch(INPUT) == CONFIG
        assert len(frames) == 4 and token[-1] not in frames
        store = attach(other)
        assert launch(INPUT) == tuning.tactic_to_config(OTHER)
        store.publish(KEY, NAME, list(WIN))
        autotune_v2_reload()
        assert launch(INPUT) == CONFIG

    @pytest.mark.parametrize(
        "policy", [None, MeasurementPolicy(execution_mode="eager")]
    )
    def test_same_store_replay_frame_and_semantic_transitions(self, policy):
        t, token = self.t, self.t.get_served_cache_token
        initial = token(OP)
        assert t.disk_cache_enabled
        with autotune_v2("replay", persistent_cache=False):
            assert not t.disk_cache_enabled and token(OP) != initial
        assert token(OP) == initial

        store = attach(policy=policy)
        store.publish(KEY, NAME, list(WIN), fields(), POLICY)
        ambient = token(OP)
        assert len(ambient) == 8
        with build(False) as ws:
            assert ws.prepare([SHAPE])[SHAPE] == CONFIG
            with (
                autotune_v2("replay", cache_root=store.root, measurement_policy=policy),
                patch.object(t, "_lock", object()),
                no_resolve(ws),
            ):
                assert token(OP) == ambient
                assert ws.tuned_launch_config(INPUT) == CONFIG
            with no_resolve(ws):
                assert token(OP) == ambient
                assert ws.tuned_launch_config(INPUT) == CONFIG
            with autotune_v2(
                "replay", cache_scope="context", measurement_policy=policy
            ):
                assert t._active_managed_store is store
                assert token(OP) != ambient and token(OP)[1]
            assert token(OP) == ambient
            with patch.object(
                t, "_managed_cache", type(store)(store.manifest, store.root)
            ):
                assert token(OP) != ambient
            for persist in (False, True):
                with autotune_v2(
                    "replay",
                    persistent_cache=persist,
                    cache_scope="context",
                    measurement_policy=policy,
                ):
                    before = token(OP)
                    assert t.disk_cache_enabled == persist and before != ambient
                with autotune_v2(
                    "replay",
                    persistent_cache=persist,
                    cache_scope="context",
                    measurement_policy=MeasurementPolicy(cold_l2=True),
                ):
                    assert token(OP) != before
                assert token(OP) == ambient

            frames = set()
            for _ in range(2):
                with autotune_v2(
                    "replay", measurement_policy=policy, replay_report=ReplayCoverage()
                ) as report:
                    frame = token(OP)
                    assert frame != ambient
                    frames.add(frame[-1])
                    assert ws.tuned_launch_config(INPUT) == CONFIG
                    with no_resolve(ws):
                        assert token(OP) == frame
                        assert ws.tuned_launch_config(INPUT) == CONFIG
                    assert report.hits == 1
            assert len(frames) == 2
            with autotune(False, tactic_overrides={KEY: [NAME, OTHER]}):
                assert token(OP) != ambient
                assert ws.tuned_launch_config(INPUT) == tuning.tactic_to_config(OTHER)
            assert token(OP) == ambient and ws.tuned_launch_config(INPUT) == CONFIG

            other = self.root / "other"
            attach(other, "context", policy).publish(KEY, NAME, list(OTHER))
            for scope in ("process", "context"):
                for _ in range(2):
                    with autotune_v2(
                        "replay",
                        cache_scope=scope,
                        cache_root=other,
                        measurement_policy=policy,
                    ):
                        assert token(OP) != ambient
                        assert ws.tuned_launch_config(INPUT) == tuning.tactic_to_config(
                            OTHER
                        )
                    if scope == "process":
                        assert attach(policy=policy) is store
                    assert token(OP) == ambient
                    assert ws.tuned_launch_config(INPUT) == CONFIG

        with autotune(False, cache=str(self.file)):
            assert token(OP) != ambient
        write_json(self.file, {})
        before = token(OP)
        assert t.load_configs(str(self.file)) and token(OP) != before
        for invalidate in (t.clear_cache, autotune_v2_reload):
            before = token(OP)
            invalidate()
            assert token(OP) != before

    def test_warm_sync_error_skips_resolution(self):
        with build(False) as ws:
            ws.tuned_launch_config(INPUT)
            with (
                no_resolve(ws),
                patch.object(
                    self.t, "get_served_cache_token", side_effect=OSError("sync")
                ),
                pytest.raises(OSError, match="sync"),
            ):
                ws.tuned_launch_config(INPUT)

    @pytest.mark.parametrize("winner", ["seed", "unprovenanced", "measured"])
    def test_same_store_strict_replay(self, winner):
        token = self.t.get_served_cache_token
        store = attach()
        if winner != "seed":
            store.publish(
                KEY, NAME, list(WIN), fields(), POLICY if winner == "measured" else None
            )
        with build(False) as ws:
            with scoped_v2():
                before = token(OP)
                if winner == "seed":
                    with logged_warnings("running seed"):
                        assert ws.tuned_launch_config(INPUT) == ws.launch_config(INPUT)
                else:
                    assert ws.tuned_launch_config(INPUT) == CONFIG
            with autotune_v2("replay", cache_scope="context", strict_replay=True):
                strict = token(OP)
                assert strict != before
                if winner != "measured":
                    reason = (
                        "strict replay miss" if winner == "seed" else "policy_mismatch"
                    )
                    with pytest.raises(RuntimeError, match=reason):
                        ws.tuned_launch_config(INPUT)
                    return
                assert ws.tuned_launch_config(INPUT) == CONFIG
                with (
                    autotune(
                        False, tuning_buckets=(2, 4), round_up=True, max_candidates=3
                    ),
                    no_resolve(ws),
                ):
                    assert token(OP) == strict
                    assert ws.tuned_launch_config(INPUT) == CONFIG
                for override in (
                    dict(cuda_graph_profile_replays=5),
                    dict(max_candidates=0),
                ):
                    with autotune(False, **override):
                        assert token(OP) != strict
                        with pytest.raises(RuntimeError, match="policy_mismatch"):
                            ws.tuned_launch_config(INPUT)
                    assert token(OP) == strict
                    assert ws.tuned_launch_config(INPUT) == CONFIG

    def test_store_token_transitions(self):
        t, other = self.t, self.root / "other"
        token = t.get_served_cache_token
        initial = token(OP)
        with scoped_v2():
            assert token(OP) != initial
        assert token(OP) == initial
        store = attach()
        ambient = token(OP)
        assert ambient != initial and len(ambient) == 8
        store.publish(KEY, NAME, list(WIN))
        with build(False) as ws:
            assert ws.prepare([SHAPE])[SHAPE] == CONFIG
            with scoped_v2(root=other):
                assert token(OP) != ambient
            assert token(OP) == ambient
            attach(other).publish(KEY, NAME, list(OTHER))
            assert token(OP) != ambient
            assert attach() is store
            with patch.object(t, "_lock", object()), no_resolve(ws):
                assert token(OP) == ambient
                assert ws.tuned_launch_config(INPUT) == CONFIG
            # A workspace that ran on B must drop B's answer on return to A.
            attach(other)
            assert ws.tuned_launch_config(INPUT) == tuning.tactic_to_config(OTHER)
            attach()
            assert token(OP) == ambient
            assert ws.tuned_launch_config(INPUT) == CONFIG
            autotune_v2_reload()
            assert token(OP) != ambient

    def test_store_token_identity(self, monkeypatch):
        t, token = self.t, self.t.get_served_cache_token
        store = attach()
        ambient = token(OP)
        with patch.object(t, "_managed_cache", type(store)(store.manifest, store.root)):
            assert token(OP) != ambient
        identities = set()
        for persist in (False, True):
            for policy in (None, MeasurementPolicy(execution_mode="eager")):
                with autotune_v2(
                    "replay",
                    persistent_cache=persist,
                    measurement_policy=policy,
                    cache_scope="context",
                ):
                    # Compare the partition independently of disk permissions.
                    identities.add(token(OP)[0])
                    assert t.has_managed_store == persist
                assert token(OP) == ambient
        assert len(identities) == 4
        monkeypatch.setattr(autotuner, "_collect_metadata", lambda: {"gpu": "other"})
        assert attach().env_hash != store.env_hash
        assert token(OP) != ambient

    def test_store_token_publication(self):
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 4 - tactic
        t, group = self.t, (0, 1)
        runner = AliasRunner(group)
        with autotune_v2("tune"):
            token = t.get_served_cache_token
            before = token(OP, group)
            unrelated = token(OP, (0, 2)), token("other", group)
            assert t.choose_one(OP, [runner], TuningConfig(), [INPUT]) == (runner, 0)
            assert token(OP, group)[-3] > before[-3]
            assert (token(OP, (0, 2)), token("other", group)) == unrelated

    def test_rejected_legacy_snapshot(self):
        t, a, b = self.t, (0, 1, 2, 3), (0, 1, 2, 4)
        tune(build(False, group=b))
        write_json(self.file, {KEY: [NAME, OTHER]})
        assert t.load_configs(str(self.file))
        with build(False, group=a) as ws:
            args = OP, [ws._runner], (SHAPE,), PLAN, [INPUT]
            t._discard_profile_cache(*args, record_group_rejection=True)
            assert not t.search_cache(*args)[0]
            assert not t.get_served_configs(OP, group=a)
            assert t.get_served_configs(OP, group=b)[KEY] == (NAME, WIN)
            attach()
            assert t.get_served_configs(OP, group=a)[KEY] == (NAME, OTHER)

    @pytest.mark.parametrize(
        "managed,prepublished", [(False, False), (True, False), (True, True)]
    )
    def test_group_rejection(self, managed, prepublished):
        t, a, b, key = self.t, (0, 1), (0, 2), str(fields(2))
        write_json(self.file, {key: [NAME, OTHER, ["old"]]})
        if managed:
            store = attach()
            if prepublished:
                store.publish(key, NAME, list(OTHER))
        else:
            assert t.load_configs(str(self.file), group=b)
            assert t.load_configs(str(self.file), group=a)
        with build(False, group=a) as ws:
            args = OP, [ws._runner], (SHAPE,), PLAN, [INPUT]
            t._discard_profile_cache(*args, record_group_rejection=True)
            if managed and not prepublished:
                store.publish(key, NAME, list(OTHER))
            elif not managed:
                assert t.load_configs(str(self.file), group=a)
                assert key not in t._group_file_configs[a]
            assert not t.get_served_configs(OP, group=a)
            assert t.get_served_configs(OP, group=b)[key] == (NAME, OTHER)
            with build(False, group=b) as other:
                assert other.tuned_launch_config(INPUT) == tuning.tactic_to_config(
                    OTHER
                )
                tune(other)
            if not managed:
                assert t.load_configs(str(self.file), group=a)
            assert not t.search_cache(*args)[0]
            assert not t.get_served_configs(OP, group=a)
            assert t.get_served_configs(OP, group=b)[key] == (NAME, WIN)

    def test_collective_legacy_alias_rejection(self):
        class LegacyRunner(AliasRunner):
            def get_cache_key_extras(self, inputs):
                return ("current", inputs[0].shape[0])

            def legacy_cache_key_extras(self, inputs):
                return (("legacy", inputs[0].shape[0]),)

            def validate_cached_tactic(self, inputs, tactic):
                return True

        t, store = self.t, attach()
        a, b = (0, 1), (0, 2)
        runner, sibling = LegacyRunner(a), LegacyRunner(b)
        args = OP, [runner], (SHAPE,), PLAN, [INPUT]
        profile = [INPUT.expand(2, -1)]
        key = t._get_cache_key(OP, runner, (SHAPE,), PLAN, ("current", 1))
        legacy = replace(key, extras=("legacy", 1))
        name = LegacyRunner.__name__
        store.publish(legacy.file_key, name, 0, key_fields=legacy.key_fields)
        entry = store._entry_path(legacy.file_key)
        before = entry.read_bytes()
        assert t.search_cache(*args)[:3] == (True, 0, 0)

        # A normal retune retires only the current keys. Only the legacy
        # aliases can trigger a new change signal on the next rejection.
        t._discard_profile_cache(*args, profile_inputs=profile)
        identity = t._winner_cache_identity()
        current = {key.file_key, replace(key, extras=("current", 2)).file_key}
        aliases = {legacy.file_key, replace(key, extras=("legacy", 2)).file_key}
        assert t._excluded_keys(identity, a) == current
        assert t.get_served_configs(OP, group=a)[legacy.file_key] == (name, 0)
        t._rejected_bucket(identity, a, create=True).update(current)
        reject = dict(profile_inputs=profile, record_group_rejection=True)
        hits = store._hits.copy()
        assert t._discard_change_signals(*args, **reject) == [0, 1]
        t._discard_profile_cache(*args, **reject)
        assert t._discard_change_signals(*args, **reject) == [0, 0]
        assert t._group_rejected_file_keys[identity, a] == current | aliases
        assert store._hits == hits and entry.read_bytes() == before
        for _ in range(2):
            assert not t.search_cache(*args)[0]
            assert not t.get_served_configs(OP, group=a)
            assert t.get_served_configs(OP, group=b)[legacy.file_key] == (name, 0)
            assert t.search_cache(OP, [sibling], (SHAPE,), PLAN, [INPUT])[:3] == (
                True,
                0,
                0,
            )
            autotune_v2_reload()

        # A fresh process has no local rejection and can still use the
        # shared alias until its own collective rejects it.
        restarted = fresh(managed=True)
        assert restarted.search_cache(*args)[:3] == (True, 0, 0)
        restarted._discard_profile_cache(*args, **reject)
        assert not restarted.search_cache(*args)[0]

    @pytest.mark.parametrize("group", [None, (0, 1, 2, 4)])
    def test_provisional_retired_legacy(self, group):
        write_json(self.file, {KEY: [NAME, OTHER]})
        with build(self.file, group=group) as ws:
            self.check_retired(ws, KEY, self.file)

    def check_retired(self, ws, key, path, *, managed=False):
        t, b = AutoTuner.get(), ws.group
        ranks = ws._runner.collective_ranks
        args = OP, [ws._runner], (SHAPE,), PLAN, [INPUT]
        original = path.read_bytes()
        assert t.search_cache(*args)[:3] == (True, 0, OTHER)
        t._discard_profile_cache(*args, record_group_rejection=True)
        identity = t._winner_cache_identity()

        def check_rejection(retired):
            assert (key in t._rejected_bucket(identity, ranks)) == retired
            assert (key in t._invalidated_file_keys) == (retired and ranks is None)

        def check_winner():
            assert t.search_cache(*args)[:3] == (True, 0, WIN)
            assert t.get_served_configs(OP, group=b) == {key: (NAME, WIN)}
            assert ws.tuned_launch_config(INPUT) == CONFIG

        def reload():
            if managed:
                dist.barrier(group=b)
                autotune_v2_reload()
            else:
                t.profiling_cache.clear()
                assert t.load_configs(str(path), group=b)

        check_rejection(True)
        with short_run_warning(ws.rank):
            tune(ws, warmup=1, repeat=1)
        assert path.read_bytes() == original
        check_winner()
        check_rejection(True)
        reload()
        assert not t.get_served_configs(OP, group=b)
        assert not t.search_cache(*args)[0]
        with logged_warnings("no entry for this workspace"):
            assert ws.tuned_launch_config(INPUT) == ws.launch_config(INPUT)
        if managed and not ws.rank:
            assert t.get_served_configs(OP, group=(0, 1)) == {key: (NAME, OTHER)}
        if not managed:
            # With no explicit measurement policy, memory-only v2 can share
            # the legacy partition. It still cannot restore a retired file.
            with scoped_v2(persist=False):
                tune(ws)
                check_winner()
            check_rejection(True)
            reload()
            assert not t.search_cache(*args)[0]
        tune(ws)
        check_rejection(False)
        check_winner()
        if managed:
            assert json.loads(path.read_text())["tactic"] == list(WIN)
        else:
            assert read_tactic(path, key) == WIN
        reload()
        check_winner()

    @pytest.mark.parametrize("reload", [False, True])
    def test_failed_republish(self, reload):
        t, store, b = self.t, attach(), (0, 2)
        key = str(fields(2))
        store.publish(key, NAME, list(OTHER), fields(2))
        scope = t._winner_cache_identity(), b
        with build(False, group=b) as ws:
            args = OP, [ws._runner], (SHAPE,), PLAN, [INPUT]
            t._discard_profile_cache(*args, record_group_rejection=True)
            with (
                patch(
                    "flashinfer.autotune_cache._atomic_write_json", side_effect=OSError
                ),
                pytest.raises(ValueError, match="managed cache write failed"),
            ):
                tune(ws)
            assert t.search_cache(*args)[:3] == (True, 0, WIN)
            assert key in t._group_rejected_file_keys[scope]
            assert t.get_served_configs(OP, group=(0, 1)) == {key: (NAME, OTHER)}
            if reload:
                autotune_v2_reload()
                assert not t.search_cache(*args)[0]
            self.profile.reset_mock()
            tune(ws)
            assert self.profile.called == reload
            assert key not in t._group_rejected_file_keys[scope]
            autotune_v2_reload()
            assert t.search_cache(*args)[:3] == (True, 0, WIN)

    def shared_store(self, root, rank, shapes, tactic=WIN, *, policy=None):
        shared = root / "shared"
        keys = [fields(2, hidden=hidden) for _, hidden in shapes]
        if not rank:
            seed = attach(shared, policy=policy)
            for key in keys:
                seed.publish(str(key), NAME, list(tactic), key, POLICY)
        dist.barrier()
        t = fresh()
        store = attach(shared, policy=policy)
        expected = {str(key): (NAME, tactic) for key in keys}
        assert set(store._hits) == expected.keys()
        assert set(t._managed_decoded) == {
            (str(store.root), store.env_hash, key) for key in keys
        }
        return t, store, expected

    def store_state(self, t, store):
        assert not store._missing
        return (
            t._managed_decoded.copy(),
            store._hits.copy(),
            {key: store._entry_path(key).read_bytes() for key in store._hits},
        )

    def test_group_managed_discard_preserves_shared_store(self):
        a, b, shapes = (0, 1), (0, 2), (SHAPE, (1, 2048))
        unprepared = torch.empty(shapes[1], dtype=INPUT.dtype)
        t, store, expected = self.shared_store(self.root, 0, shapes)
        with (
            build(False, group=a, tune_batches=(1,)) as ws_a,
            build(False, group=b, tune_batches=(1,)) as ws_b,
        ):
            assert ws_a.prepare([SHAPE])[SHAPE] == CONFIG
            token = t.get_served_cache_token
            token_a, digest_a = token(OP, a), ws_a._cache_digest()
            state = self.store_state(t, store)
            assert t.get_served_configs(OP, group=b) == expected
            for probe in (INPUT, unprepared):
                args = OP, [ws_b._runner], (tuple(probe.shape),), PLAN, [probe]
                before = token(OP, b)
                for reject in (False, False, True, True):
                    t._discard_profile_cache(*args, record_group_rejection=reject)
                    assert token(OP, b)[-3] == before[-3] + 1
                    assert not t.search_cache(*args)[0]
            assert not t.get_served_configs(OP, group=b)
            assert token(OP, a) == token_a
            assert self.store_state(t, store) == state
            assert t.get_served_configs(OP, group=a) == expected
            assert ws_a._cache_digest() == digest_a
            with no_resolve(ws_a):
                assert ws_a.tuned_launch_config(INPUT) == CONFIG
            assert ws_a.tuned_launch_config(unprepared) == CONFIG

    @pytest.mark.parametrize("managed", [False, True])
    @pytest.mark.parametrize("group", [None, (0, 1)])
    def test_alias_hash_changing_retune(self, managed, group):
        t, r, cfg = fresh(managed), AliasRunner(group), TuningConfig()
        key = t._get_cache_key(OP, r, (SHAPE,), cfg)
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 3 - tactic
        with autotune(True):
            assert t.choose_one(OP, [r], cfg, [INPUT]) == (r, 0)
            r.tactics = (0, 2)
            assert hash(r) != key.runner_hash
            assert t.choose_one(OP, [r], cfg, [INPUT]) == (r, 2)
        assert t.search_cache(OP, [r], (SHAPE,), cfg, [INPUT])[:3] == (True, 0, 2)
        assert t.get_served_configs(OP, group=group) == {
            key.file_key: ("AliasRunner", 2)
        }

    @pytest.mark.parametrize("method", ["assign", "update", "ior"])
    def test_alias_rewrite(self, method):
        t, cfg = self.t, TuningConfig()
        k1 = t._get_cache_key(OP, AliasRunner(), (SHAPE,), cfg)
        k2 = replace(k1, runner_hash=k1.runner_hash + 1)
        cache = t.profiling_cache
        cache.setdefault(k1, (0, None))
        cache[k2] = (1, None)
        if method == "assign":
            cache[k1] = (3, None)
        elif method == "update":
            cache.update({k1: (3, None)})
        else:
            cache |= {k1: (3, None)}
        assert cache.setdefault(k2, (4, None)) == (1, None)
        assert t.get_served_configs(OP) == {k1.file_key: ("AliasRunner", 3)}
        t.save_configs(str(self.file))
        assert read_tactic(self.file, k1.file_key) == 3 and not t._dirty

    @pytest.mark.parametrize("loaded", [False, True])
    @pytest.mark.parametrize("blocked", [0, 2])
    def test_alias_blocklisted(self, loaded, blocked):
        t, cfg, a, b = self.t, TuningConfig(), (0, 1), (0, 2)
        r1, r2 = AliasRunner(a), AliasRunner(a, (0, 2))
        k1 = t._get_cache_key(OP, r1, (SHAPE,), cfg)
        k2 = t._get_cache_key(OP, r2, (SHAPE,), cfg)
        path, key = str(self.file), k1.file_key
        assert k1 != k2 and key == k2.file_key
        if loaded:
            write_json(self.file, {key: ["AliasRunner", 1]})
            assert t.load_configs(path)
        t._cache_profile_result(k1, None, cfg, 0, {})
        t._cache_profile_result(k2, None, cfg, 2, {})
        listing = self.root / "blocklist.json"

        def block(tactic):
            write_json(listing, {"invalid_tactics": {f"{OP}::AliasRunner": [tactic]}})
            assert t._blocklist.load(str(listing))

        for excluded, want in ((blocked, 0 if blocked == 2 else 2), (3, 2)):
            block(excluded)
            runner, winner = (r1, k1) if want == 0 else (r2, k2)
            args = OP, [runner], (SHAPE,), cfg, [INPUT]
            assert t.search_cache(*args)[:3] == (True, 0, want)
            assert t.get_served_configs(OP, group=a) == {key: ("AliasRunner", want)}
            t.save_configs(path)
            assert read_tactic(self.file, key) == want and not t._dirty
            saved = t._saved_tuned_generations[path][a, key]
            assert saved == t.profiling_cache._key_generations[winner]
            if want == 0:
                assert saved < t.profiling_cache._key_generations[k2]
            reloaded = AutoTuner()
            assert reloaded.load_configs(path)
            assert reloaded.search_cache(*args)[:3] == (True, 0, want)

        block(2)
        t._cache_profile_result(k1, None, cfg, 3, {})
        t._cache_profile_result(replace(k2, collective_ranks=b), None, cfg, 2, {})
        assert t.get_served_configs(OP) == {key: ("AliasRunner", 3)}

    @pytest.mark.parametrize(
        "case",
        [
            "no_load",
            "scoped",
            "scoped_load_only",
            "other_path",
            "unscoped_load",
            "ungrouped",
            "choose_one",
        ],
    )
    def test_saved_alias_fallback(self, case):
        t, cfg, a = self.t, TuningConfig(), (0, 1)
        group = None if case in ("ungrouped", "choose_one") else a
        first, second = AliasRunner(group), AliasRunner(group, (0, 2))
        k1 = t._get_cache_key(OP, first, (SHAPE,), cfg)
        path, key = str(self.file), k1.file_key
        scoped_load = case in ("scoped", "scoped_load_only")
        old = (
            self.file
            if scoped_load or case == "unscoped_load"
            else self.root / "old.json"
        )
        if case != "no_load":
            write_json(old, {key: ["AliasRunner", 1]})
        if case == "choose_one":
            self.profile.side_effect = lambda r, i, tactic, *a, **kw: 3 - tactic
            with autotune(True):
                assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 0)
                assert t.choose_one(OP, [second], cfg, [INPUT]) == (second, 2)
        else:
            if case != "no_load":
                assert t.load_configs(str(old), group=a if scoped_load else None)
            k2 = t._get_cache_key(OP, second, (SHAPE,), cfg)
            t._cache_profile_result(k1, None, cfg, 0, {})
            t._cache_profile_result(k2, None, cfg, 2, {})

        def save(expected, generation, scope):
            t.save_configs(path, group=scope)
            assert read_tactic(self.file, key) == expected
            assert t._saved_tuned_generations[path][group, key] == generation
            assert not t._dirty

        save(2, 2, group)
        if case == "choose_one":
            assert t.load_configs(str(old))
        scope = None if case == "scoped_load_only" else group
        self.block_alias(t, 2)
        assert t.get_served_configs(OP, group=group) == {key: ("AliasRunner", 0)}
        assert t.search_cache(OP, [first], (SHAPE,), cfg, [INPUT])[:3] == (True, 0, 0)
        expected = (False, 0, -1) if case in ("no_load", "ungrouped") else (True, 0, 1)
        assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT])[:3] == expected
        save(0, 1, scope)

        # The fallback is already saved, so a second save must yield.
        writer, other = AutoTuner(), AliasRunner(tactics=(99,))
        with patch.object(AutoTuner, "_instance", writer), autotune(True):
            assert writer.choose_one(OP, [other], cfg, [INPUT]) == (other, 99)
        writer.save_configs(path)
        assert read_tactic(self.file, key) == 99
        save(99, 1, scope)

        self.block_alias(t, 3)
        assert t.get_served_configs(OP, group=group) == {key: ("AliasRunner", 2)}
        save(2, 2, scope)

    def test_saved_alias_fallback_keeps_dirty_across_files(self):
        t, cfg, a, b = self.t, TuningConfig(), (0, 1), (0, 2)
        k1 = t._get_cache_key(OP, AliasRunner(a), (SHAPE,), cfg)
        k2 = replace(k1, runner_hash=k1.runner_hash + 1)
        path = str(self.file)
        t._cache_profile_result(k1, None, cfg, 0, {})
        t._cache_profile_result(k2, None, cfg, 2, {})
        t.save_configs(path, group=a)
        assert read_tactic(self.file, k1.file_key) == 2 and not t._dirty
        assert t._saved_tuned_generations[path][a, k1.file_key] == 2

        listing = self.root / "blocklist.json"
        write_json(listing, {"invalid_tactics": {f"{OP}::AliasRunner": [2]}})
        assert t._blocklist.load(str(listing))
        other = replace(k1, custom_op="other", collective_ranks=b)
        t._cache_profile_result(other, None, cfg, 3, {})
        assert t._dirty
        sibling = self.root / "b.json"
        t.save_configs(str(sibling), group=b)
        assert read_tactic(sibling, other.file_key) == 3
        assert t._dirty
        t.save_configs(path, group=a)
        assert read_tactic(self.file, k1.file_key) == 0 and not t._dirty
        assert t._saved_tuned_generations[path][a, k1.file_key] == 1

    @pytest.mark.parametrize("both", [False, True])
    @pytest.mark.parametrize(
        "case, expected",
        [
            ("unscoped", 0),
            ("scoped", 0),
            ("scoped_load", 0),
            ("choose_one", 0),
            ("other_path", 0),
            ("no_load", 0),
            ("never_saved", 1),
            ("sibling", 1),
        ],
    )
    def test_blocked_alias_preserves_saved_or_loaded(self, case, expected, both):
        t, cfg, a, b = self.t, TuningConfig(), (0, 1), (0, 2)
        r1 = AliasRunner(None if case == "choose_one" else a)
        k1 = t._get_cache_key(OP, r1, (SHAPE,), cfg)
        path, key = str(self.file), k1.file_key
        old = (
            self.file
            if case in ("unscoped", "scoped", "scoped_load")
            else self.root / "old.json"
        )
        write_json(old, {key: ["AliasRunner", 1]})
        if case == "choose_one":
            r2 = AliasRunner(tactics=(0, 2))
            self.profile.side_effect = lambda r, i, tactic, *a, **kw: 3 - tactic
            with autotune(True):
                assert t.choose_one(OP, [r1], cfg, [INPUT]) == (r1, 0)
                t.save_configs(path)
                assert t.choose_one(OP, [r2], cfg, [INPUT]) == (r2, 2)
            assert t.load_configs(str(old))
        else:
            group = {"scoped": a, "scoped_load": a, "sibling": b}.get(case)
            if case != "no_load":
                assert t.load_configs(str(old), group=group)
            t._cache_profile_result(k1, None, cfg, 0, {})
            if case != "never_saved":
                t.save_configs(path, group=a)
            k2 = replace(k1, runner_hash=k1.runner_hash + 1)
            t._cache_profile_result(k2, None, cfg, 2, {})
        if not both:
            t.profiling_cache.pop(k1)
        assert len(t.profiling_cache) == (2 if both else 1)
        if case != "never_saved":
            assert read_tactic(self.file, key) == 0
        listing = self.root / "blocklist.json"
        for blocked, want in (([0, 2] if both else [2], expected), ([3], 2)):
            write_json(listing, {"invalid_tactics": {f"{OP}::AliasRunner": blocked}})
            assert t._blocklist.load(str(listing))
            if want != 2:
                assert t.get_served_configs(OP) == (
                    {} if case == "no_load" else {key: ("AliasRunner", 1)}
                )
            t.save_configs(path, group=a if case == "scoped" else None)
            assert read_tactic(self.file, key) == want and not t._dirty
        if case == "sibling":
            assert t._group_file_configs[b][key][:2] == ("AliasRunner", 1)

    def test_provisional_preserves_sibling_load(self):
        t, cfg, a, b = self.t, TuningConfig(), (0, 1), (0, 2)
        key = t._get_cache_key(OP, AliasRunner(a), (SHAPE,), cfg)
        assert t._cache_profile_result(key, None, cfg, 0, {}) is True
        t.save_configs(str(self.file), group=a)
        with t._suppress_managed_publish():
            assert t._cache_profile_result(key, None, cfg, 2, {}) is True
        sibling = self.root / "b.json"
        write_json(sibling, {key.file_key: ["AliasRunner", 1]})
        assert t.load_configs(str(sibling), group=b)
        t.save_configs(str(self.file))
        assert read_tactic(self.file, key.file_key) == 1

    def test_provisional_alias_preserves_saved_generation(self):
        t, cfg, a, b = self.t, TuningConfig(), (0, 1), (0, 2)
        k1 = t._get_cache_key(OP, AliasRunner(a), (SHAPE,), cfg)
        k2 = replace(k1, runner_hash=k1.runner_hash + 1)
        path = str(self.file)
        t._cache_profile_result(k1, None, cfg, 0, {})
        t.save_configs(path, group=a)
        assert read_tactic(self.file, k1.file_key) == 0 and not t._dirty
        with t._suppress_managed_publish():
            t._cache_profile_result(k2, None, cfg, 2, {})
        other = replace(k1, custom_op="other", collective_ranks=b)
        t._cache_profile_result(other, None, cfg, 3, {})
        assert t._dirty
        t.save_configs(str(self.root / "b.json"), group=b)
        dirty = t._dirty
        writer = AutoTuner()
        writer._cache_profile_result(k1, None, cfg, 99, {})
        writer.save_configs(path, group=a)
        assert read_tactic(self.file, k1.file_key) == 99
        t.save_configs(path)
        assert (dirty, read_tactic(self.file, k1.file_key)) == (False, 99)
        assert t.profiling_cache._key_generations[k1] == 1
        assert t.profiling_cache._key_generations[k2] == 2
        assert t._saved_tuned_generations[path][a, k1.file_key] == 1

    @pytest.mark.parametrize("pop_newest", [False, True])
    def test_alias_pop_preserves_unsaved_winner(self, pop_newest):
        t, cfg, a, b = self.t, TuningConfig(), (0, 1), (0, 2)
        k1 = t._get_cache_key(OP, AliasRunner(a), (SHAPE,), cfg)
        k2 = replace(k1, runner_hash=k1.runner_hash + 1)
        t._cache_profile_result(k1, None, cfg, 0, {})
        t._cache_profile_result(k2, None, cfg, 2, {})
        t.profiling_cache.pop(k2 if pop_newest else k1)
        remaining, generation, tactic = (k1, 1, 0) if pop_newest else (k2, 2, 2)
        t.save_configs(str(self.root / "b.json"), group=b)
        assert t._dirty
        assert t.profiling_cache._key_generations == {remaining: generation}
        assert t._tuned_file_key_generations == {(a, k1.file_key): generation}
        t.save_configs(str(self.file), group=a)
        assert read_tactic(self.file, k1.file_key) == tactic and not t._dirty

    @pytest.mark.parametrize("managed", [False, True])
    @pytest.mark.parametrize("durable", [0, 2])
    def test_alias_provisional_reload(self, managed, durable):
        t, cfg = fresh(managed), TuningConfig()
        for tactic, r in ((0, AliasRunner()), (2, AliasRunner(tactics=(0, 2)))):
            key = t._get_cache_key(OP, r, (SHAPE,), cfg)
            with nullcontext() if tactic == durable else t._suppress_managed_publish():
                t._cache_profile_result(key, None, cfg, tactic, {})
        args = OP, [r], (SHAPE,), cfg, [INPUT]
        assert t.search_cache(*args)[:3] == (True, 0, 2)
        assert t.get_served_configs(OP) == {key.file_key: ("AliasRunner", 2)}
        if not managed:
            t.save_configs(str(self.file))
            assert read_tactic(self.file, key.file_key) == durable and not t._dirty
        autotune_v2_reload()
        if not managed:
            assert t.load_configs(str(self.file))
        assert t.get_served_configs(OP) == {key.file_key: ("AliasRunner", durable)}
        assert t.search_cache(*args)[:3] == (True, 0, durable)

    def test_alias_different_initial_hashes(self):
        t, cfg = self.t, TuningConfig()
        first, second = AliasRunner(), AliasRunner(tactics=(2,))
        assert hash(first) != hash(second)
        with autotune(True):
            for r, tactic in ((first, 0), (second, 2)):
                assert t.choose_one(OP, [r], cfg, [INPUT]) == (r, tactic)
        for r, tactic in ((first, 0), (second, 2)):
            hit = t.search_cache(OP, [r], (SHAPE,), cfg, [INPUT])
            assert hit[:3] == (True, 0, tactic)
        key = t._get_cache_key(OP, second, (SHAPE,), cfg)
        assert t.get_served_configs(OP) == {key.file_key: ("AliasRunner", 2)}
        self.block_alias(t, 2)
        assert t.search_cache(OP, [first], (SHAPE,), cfg, [INPUT])[:3] == (True, 0, 0)
        miss = (False, 0, -1, None)
        assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT]) == miss
        assert t.get_served_configs(OP) == {key.file_key: ("AliasRunner", 0)}

    @pytest.mark.parametrize(
        "source",
        [
            "search_cache",
            "choose_one",
            "rank_tactics",
            "managed_promoted",
            "batch_cache_hits",
        ],
    )
    @pytest.mark.parametrize(
        "next_tactic", [2, 3, pytest.param(None, id="both-mutate")]
    )
    def test_alias_distinct_live_runners(self, source, next_tactic):
        batch = source == "batch_cache_hits"
        managed = source == "managed_promoted"
        ranked = source == "rank_tactics"
        cls = BatchAliasRunner if batch else AliasRunner
        first, second = cls(), cls()
        assert hash(first) == hash(second)
        cfg = tuning.pcie_ipc_tuning_config((1, 2)) if batch else TuningConfig()
        t = fresh(managed)
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 4 - tactic

        def lookup(runner):
            return t.search_cache(OP, [runner], (SHAPE,), cfg, [INPUT])

        def choose(runner, tactic):
            assert t.choose_one(OP, [runner], cfg, [INPUT]) == (runner, tactic)

        def rank(runner):
            return t.rank_tactics(OP, [runner], cfg, [INPUT], k=2)

        with autotune_v2(tuning_buckets=(1, 2)) if batch else autotune(True):
            if ranked:
                assert rank(first) == [0]
            else:
                choose(first, 0)
        if managed:
            t = fresh(True)
            assert not t._winner_cache()
            assert lookup(first) == (True, 0, 0, None)
        old = set(t._winner_cache())
        assert len(old) == (2 if batch else 1)
        calls = self.profile.call_count
        with autotune_v2(tuning_buckets=(1, 2)) if batch else autotune(True):
            if ranked:
                assert rank(second) == [0]
            elif batch:
                with (
                    patch(TUNE_GROUP, (0, 1)),
                    patch.object(t, "search_cache", wraps=t.search_cache) as search,
                ):
                    choose(second, 0)
                    # Only the final runtime lookup, no per-profile searches.
                    assert search.call_count == 1
            elif source == "choose_one":
                choose(second, 0)
            else:
                assert lookup(second)[:3] == (True, 0, 0)
            assert self.profile.call_count == calls
            first.tactics = (0, 2)
            if next_tactic is None:
                second.tactics = first.tactics
                if ranked:
                    assert rank(first) == [2, 0]
                else:
                    choose(first, 2)
                self.block_alias(t, 2, cls)
                assert lookup(first) == lookup(second) == (False, 0, -1, None)
                assert t.get_served_configs(OP) == {}
                assert old.isdisjoint(t._winner_cache())
                assert old.isdisjoint(t._ranked_cache())
                return
            if ranked:
                assert rank(first) == [2, 0]
                calls = self.profile.call_count
                assert rank(second) == [0]
                assert self.profile.call_count == calls
            else:
                choose(first, 2)
            assert old <= t._winner_cache().keys()
            assert lookup(first)[:3] == (True, 0, 2)
            self.block_alias(t, 2, cls)
            assert lookup(first) == (False, 0, -1, None)
            assert lookup(second)[:3] == (True, 0, 0)
            assert t.get_served_configs(OP) == {
                key.file_key: (cls.__name__, 0) for key in old
            }
            if not (managed or batch):
                t.save_configs(str(self.file))
                for key in old:
                    assert read_tactic(self.file, key.file_key) == 0

            self.block_alias(t, 4, cls)
            second.tactics = (0, next_tactic)
            calls = self.profile.call_count
            choose(second, next_tactic)
            assert (self.profile.call_count == calls) == (next_tactic == 2)
            assert old.isdisjoint(t._winner_cache())
            assert old.isdisjoint(t._ranked_cache())
            assert all(
                (t._winner_cache_identity(), key) not in t._alias_key_consumers
                for key in old
            )

    def test_alias_batch_replaced_during_agreement(self):
        t, cfg = self.t, tuning.pcie_ipc_tuning_config((1, 2))
        first, second = BatchAliasRunner(), BatchAliasRunner()
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 4 - tactic
        probe = t._batch_cache_hits
        with autotune_v2(tuning_buckets=(1, 2)):
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 0)
            winners = t._winner_cache()
            other = next(k for k in winners if k.nearest_profile != (SHAPE,))

            def replace_after_probe(*args):
                batch = probe(*args)
                assert batch is not None and id(second) not in t._runner_alias_keys
                # A concurrent publication can have equal values but new ownership.
                tactic, profile = winners[other]
                winners[other] = (tactic, profile)
                return batch

            with (
                patch(TUNE_GROUP, (0, 1)),
                patch.object(t, "_batch_cache_hits", replace_after_probe),
            ):
                assert t.choose_one(OP, [second], cfg, [INPUT]) == (second, 0)
            identity = t._winner_cache_identity()
            assert id(second) not in t._alias_key_consumers[identity, other]
            assert len(t._runner_alias_keys[id(second)][1]) == 1

    @pytest.mark.parametrize("contended", [False, True])
    def test_alias_consumer_gc(self, contended):
        t, cfg, first, second = self.t, TuningConfig(), AliasRunner(), AliasRunner()
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 4 - tactic
        with autotune(True):
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 0)
        old = next(iter(t.profiling_cache))
        token = t.get_served_cache_token(OP)
        assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT])[:3] == (True, 0, 0)
        winner = t.profiling_cache[old]
        consumers = t.profiling_cache._hit_consumers[id(winner)][3]
        assert consumers[id(second)]() is second
        assert t._alias_key_consumers[None, old] == {id(first)}
        refs = [second]
        del second
        with ThreadPoolExecutor(1) as pool, t._lock:
            pool.submit(refs.clear).result(timeout=5)
            assert not t._stale_runner_alias_refs
        # A promoted runner still queues cleanup if another thread has the lock.
        peer = AliasRunner()
        t._record_runner_alias(None, old, winner, peer)
        assert t._alias_key_consumers[None, old] == {id(first), id(peer)}
        refs.append(peer)
        del peer
        if contended:
            with ThreadPoolExecutor(1) as pool, t._lock:
                pool.submit(refs.clear).result(timeout=5)
                assert t._stale_runner_alias_refs
        else:
            refs.clear()
            gc.collect()
        assert token == t.get_served_cache_token(OP)
        assert not t._stale_runner_alias_refs
        assert t._alias_key_consumers[None, old] == {id(first)}
        first.tactics = (0, 2)
        with autotune(True):
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 2)
        assert not t._stale_runner_alias_refs
        assert set(t._runner_alias_keys) == {id(first)}
        assert (
            old not in t.profiling_cache and (None, old) not in t._alias_key_consumers
        )

    def test_alias_short_lived_and_nonweak_runner(self):
        t, cfg = self.t, TuningConfig()
        with autotune(True):
            assert t.choose_one(OP, [AliasRunner()], cfg, [INPUT])[1] == 0
        self.profile.reset_mock()
        gc.collect()
        assert not t._runner_alias_keys and not t._alias_key_consumers
        assert len(t.profiling_cache) == 1
        runner = AliasRunner()
        key, winner = next(iter(t.profiling_cache.items()))
        hits = t.profiling_cache._hit_consumers
        before = set(hits[id(winner)][3]) if hits else set()
        with patch("weakref.ref", side_effect=TypeError):
            assert t.search_cache(OP, [runner], (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                0,
                0,
            )
        assert (set(hits[id(winner)][3]) if hits else set()) == before
        with patch("weakref.ref", side_effect=TypeError):
            t._record_runner_alias(None, key, winner, runner)
        assert not t._runner_alias_keys and not t._alias_key_consumers
        assert t.search_cache(OP, [runner], (SHAPE,), cfg, [INPUT])[:3] == (True, 0, 0)
        assert hits[id(winner)][3][id(runner)]() is runner
        t._record_runner_alias(None, key, winner, runner)
        assert not hits and set(t._runner_alias_keys) == {id(runner)}

    def serving_peers(self):
        t, cfg, first, second = self.t, TuningConfig(), AliasRunner(), AliasRunner()
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 4 - tactic
        with autotune(True):
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 0)
        self.profile.reset_mock()
        key, winner = next(iter(t.profiling_cache.items()))
        assert t.choose_one(OP, [second], cfg, [INPUT]) == (second, 0)
        assert id(second) not in t._runner_alias_keys
        assert t.profiling_cache._hit_consumers[id(winner)][3][id(second)]() is second
        return cfg, first, second, key

    @pytest.mark.parametrize("tier", ["tier1", "tier1_shared_tuple", "tier2"])
    @pytest.mark.parametrize("partition", ["plain", "policy", "managed"])
    @pytest.mark.parametrize("group", [None, (0, 1)])
    @pytest.mark.parametrize(
        "mode", ["choose_one", "provisional", "direct", "rank_tactics"]
    )
    def test_same_key_remeasurement_preserves_live_consumers(
        self, tier, partition, group, mode
    ):
        t, cfg = self.t, TuningConfig()
        first, peer, mutated = (AliasRunner(group) for _ in range(3))
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 4 - tactic

        def scope(mode="tune"):
            if partition == "plain":
                return autotune(mode == "tune")
            return autotune_v2(
                mode,
                persistent_cache=partition == "managed",
                measurement_policy=MeasurementPolicy(execution_mode="eager"),
            )

        with scope():
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 0)
            identity, winners = t._winner_cache_identity(), t._winner_cache()
            key, original = next(iter(winners.items()))
            assert (identity is None) == (partition == "plain")

            def consume(runner):
                assert t.search_cache(OP, [runner], (SHAPE,), cfg, [INPUT])[:3] == (
                    True,
                    0,
                    0,
                )

            consume(peer)
            if tier == "tier2":
                t._record_runner_alias(identity, key, original, peer)
            elif tier == "tier1_shared_tuple":
                other = replace(key, custom_op="other")
                winners[other] = original
                winners.pop(other)
                assert key in winners._key_hit_consumers
                # A second live hit now resides in the value-ID table.
                extra = AliasRunner(group)
                consume(extra)
            else:
                assert id(peer) in winners._hit_consumers[id(original)][3]
            consume(mutated)
            mutated.tactics = (0, 3)
            with autotune(True, max_candidates=0):
                if mode == "direct":
                    t._cache_profile_result(key, None, cfg, 0, {}, runner=first)
                elif mode == "rank_tactics":
                    assert t.rank_tactics(OP, [first], cfg, [INPUT], k=2) == [0]
                else:
                    with (
                        t._suppress_managed_publish()
                        if mode == "provisional"
                        else nullcontext()
                    ):
                        assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 0)
            replacement = winners[key]
            assert replacement is not original
            if tier == "tier1_shared_tuple":
                assert id(extra) in t._alias_key_consumers[identity, key]
                del extra
                gc.collect()
            assert t._alias_key_consumers[identity, key] == {id(first), id(peer)}
            first.tactics = (0, 2)
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 2)
            assert winners[key] is replacement
            assert t._alias_key_consumers[identity, key] == {id(peer)}
        with scope("replay"):
            consume(peer)
        with scope():
            # Includes a provisional replacement with a stale same-key durable.
            peer.tactics = (0, 4)
            assert t.choose_one(OP, [peer], cfg, [INPUT]) == (peer, 4)
            assert key not in winners and (identity, key) not in t._alias_key_consumers

    @pytest.mark.parametrize("raises", [False, True])
    def test_same_key_remeasurement_reentrant_and_raising_hash(self, raises):
        cfg, first, peer, key = self.serving_peers()
        t = self.t
        original_hash = AliasRunner.__hash__

        def reenter(runner):
            if runner is peer:
                if raises:
                    raise RuntimeError("broken hash")
                t._cache_profile_result(key, None, cfg, 2, {}, runner=first)
            return original_hash(runner)

        with patch.object(AliasRunner, "__hash__", reenter):
            t._cache_profile_result(key, None, cfg, 1, {}, runner=first)
        assert t.profiling_cache[key] == (1 if raises else 2, None)
        assert t._alias_key_consumers[None, key] == {id(first)}
        assert id(peer) not in t._runner_alias_keys

    def test_same_key_remeasurement_peer_with_live_provisional_fallback(self):
        cfg, first, peer, key = self.serving_peers()
        t = self.t
        peer.tactics = (0, 2)
        with autotune(True), t._suppress_managed_publish():
            assert t.choose_one(OP, [peer], cfg, [INPUT]) == (peer, 2)
        old = t.profiling_cache[key]
        with autotune(True, max_candidates=0):
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 0)
        winner = t.profiling_cache[key]
        assert winner is not old
        self.profile.reset_mock()
        del first
        gc.collect()
        assert t._alias_superseded_status(None, key, winner) == (True, True)
        with autotune(True):
            assert t.choose_one(OP, [peer], cfg, [INPUT]) == (peer, 2)
        assert (
            key not in t.profiling_cache and (None, key) not in t._alias_key_consumers
        )

    @pytest.mark.parametrize("provisional", [False, True])
    def test_same_key_remeasurement_detaches_stale_provisional(self, provisional):
        t, cfg, peer = self.t, TuningConfig(), AliasRunner()
        with autotune(True):
            key = self.provisional_alias(t, cfg, peer)
        winners = t.profiling_cache
        fallback = next(k for k in winners if k != key)
        saved = {}
        with t._lock:
            t._discard_profile_cache(
                OP, [peer], (SHAPE,), cfg, [INPUT], preserved_consumers=saved
            )
            # Between distributed discard and publication, the peer accepted
            # another provisional key whose winner has since been replaced.
            stale = replace(key, runner_hash=key.runner_hash + 1)
            winners[stale] = (3, None)
            t._record_runner_alias(None, stale, winners[stale], peer, provisional=True)
            winners[stale] = (4, None)
            assert t._alias_key_consumers[None, stale] == {id(peer)}
            with t._suppress_managed_publish() if provisional else nullcontext():
                t._cache_profile_result(
                    key, None, cfg, 2, {}, preserved_consumers=saved
                )
        _, durable, pending = t._runner_alias_keys[id(peer)]
        assert list(durable.values()) == [(fallback, winners[fallback])]
        assert list(pending.values()) == [(key, winners[key])]
        assert (None, stale) not in t._alias_key_consumers
        assert t._alias_key_consumers[None, key] == {id(peer)}

    def test_same_key_remeasurement_tier1_warm_invariant(self):
        cfg, first, peer, key = self.serving_peers()
        t = self.t
        with autotune(True, max_candidates=0):
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 0)
        assert t._alias_key_consumers[None, key] == {id(first), id(peer)}
        assert t.profiling_cache._slow_alias_count == 0
        with patch.object(t, "_record_runner_alias", side_effect=AssertionError):
            for _ in range(1000):
                assert t.choose_one(OP, [AliasRunner()], cfg, [INPUT])[1] == 0
        assert len(t._runner_alias_keys) == 2 and not t._stale_runner_alias_refs
        del peer
        gc.collect()
        first.tactics = (0, 2)
        with autotune(True):
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 2)
        assert key not in t.profiling_cache

    def test_tier1_serving_hit_promotes_and_preserves_shared_winner(self):
        cfg, first, second, old = self.serving_peers()
        t = self.t
        first.tactics = (0, 2)
        with autotune(True):
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 2)
        assert t._alias_key_consumers[None, old] == {id(second)}
        self.block_alias(t, 2)
        assert t.choose_one(OP, [second], cfg, [INPUT]) == (second, 0)
        assert t.get_served_configs(OP) == {old.file_key: ("AliasRunner", 0)}

    def test_tier1_serving_hit_after_first_gc_retires_on_retune(self):
        cfg, first, second, old = self.serving_peers()
        t = self.t
        del first
        gc.collect()
        assert not t._runner_alias_keys
        second.tactics = (0, 2)
        with autotune(True):
            assert t.choose_one(OP, [second], cfg, [INPUT]) == (second, 2)
        assert (
            old not in t.profiling_cache and (None, old) not in t._alias_key_consumers
        )
        self.block_alias(t, 2)
        assert not t.get_served_configs(OP)

    def test_tier1_serving_hit_promoted_on_provisional_write_invalidates_on_gc(self):
        cfg, first, second, old = self.serving_peers()
        t = self.t
        first.tactics = (0, 2)
        with autotune(True), t._suppress_managed_publish():
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 2)
        assert id(second) in t._alias_key_consumers[None, old]
        self.block_alias(t, 2)
        assert t.get_served_configs(OP) == {old.file_key: ("AliasRunner", 0)}
        token = t.get_served_cache_token(OP)
        del second
        gc.collect()
        assert token != t.get_served_cache_token(OP)
        assert not t.get_served_configs(OP)
        t.save_configs(str(self.file))
        assert read_tactic(self.file, old.file_key) == 0

    def test_tier1_bounded_compaction_non_reused_addresses(self):
        t, cfg = self.t, TuningConfig()
        key = t._get_cache_key(OP, AliasRunner(), (SHAPE,), cfg)
        winner = t.profiling_cache[key] = (0, None)
        # Allocate all batches up front to rule out address recycling.
        batches = [[AliasRunner() for _ in range(40)] for _ in range(5)]
        for batch in batches:
            for runner in batch:
                assert t.choose_one(OP, [runner], cfg, [INPUT])[1] == 0
            entry = t.profiling_cache._hit_consumers[id(winner)]
            assert all(entry[3][id(r)]() is r for r in batch)
            assert len(entry[3]) <= 80 and entry[4] <= 128
            assert not t._stale_runner_alias_refs
            del runner
            batch.clear()

    def test_tier1_constant_tuple_interning_preserves_consumers(self):
        t, cfg, r = self.t, TuningConfig(), AliasRunner()
        cache = t.profiling_cache
        key = t._get_cache_key(OP, r, (SHAPE,), cfg)
        other = replace(key, custom_op="other")
        winner = cache[key] = (0, None)
        assert t.choose_one(OP, [r], cfg, [INPUT])[1] == 0
        cache.update({other: winner})
        assert cache._slow_alias_count == 1 and not cache._hit_consumers
        assert cache._key_hit_consumers[key][3][id(r)]() is r
        t._record_runner_alias(None, other, winner, r)
        assert t._has_live_alias_consumer(None, key, winner)
        assert len(t._runner_alias_keys[id(r)][1]) == 2
        assert not cache._key_hit_consumers
        del cache[other]
        assert cache._slow_alias_count == 0

    def test_tier1_shared_tuple_oscillation_preserves_consumers(self):
        t, cfg, first, second = self.t, TuningConfig(), AliasRunner(), AliasRunner()
        cache = t.profiling_cache
        key = t._get_cache_key(OP, first, (SHAPE,), cfg)
        k2, k3 = (
            replace(key, custom_op="other"),
            replace(key, runner_hash=key.runner_hash + 1),
        )
        winner = cache[key] = (0, None)
        assert t.choose_one(OP, [first], cfg, [INPUT])[1] == 0
        cache[k2] = winner
        assert cache._slow_alias_count == 1
        cache.pop(k2)
        assert cache._slow_alias_count == 0
        assert t.choose_one(OP, [second], cfg, [INPUT])[1] == 0
        cache |= {k3: winner}
        assert cache._slow_alias_count == 2
        assert t._has_live_alias_consumer(None, key, winner)
        assert t._alias_key_consumers[None, key] == {id(first), id(second)}
        assert not cache._hit_consumers and not cache._key_hit_consumers
        cache.popitem()
        assert cache._slow_alias_count == 0

    def test_tier1_shared_tuple_merge_compacts_dead_consumers(self):
        t, cfg = self.t, TuningConfig()
        cache = t.profiling_cache
        first = [AliasRunner() for _ in range(20)]
        second = [AliasRunner() for _ in range(20)]
        key = t._get_cache_key(OP, first[0], (SHAPE,), cfg)
        other = replace(key, custom_op="other")
        winner = cache[key] = (0, None)
        for runner in first:
            assert t.choose_one(OP, [runner], cfg, [INPUT])[1] == 0
        cache[other] = winner
        cache.pop(other)
        for runner in second:
            assert t.choose_one(OP, [runner], cfg, [INPUT])[1] == 0
        del first[2:], second[:1]
        gc.collect()
        cache[other] = winner
        hit = cache._key_hit_consumers[key]
        assert set(hit[3]) == {id(r) for r in first + second}
        assert hit[4] == 2 * len(hit[3])
        # A small incoming batch should not add dead refs below the threshold.
        cache.pop(other)
        assert t.choose_one(OP, [AliasRunner()], cfg, [INPUT])[1] == 0
        gc.collect()
        cache[other] = winner
        assert set(hit[3]) == {id(r) for r in first + second}

    @pytest.mark.parametrize("drop_peer", [False, True])
    def test_gc_invalidates_token_after_peer_durably_remeasures_provisional(
        self, drop_peer
    ):
        t, cfg, first = self.t, TuningConfig(), AliasRunner()
        peer = AliasRunner() if drop_peer else None
        other = AliasRunner(tactics=(0, 2))
        with autotune(True):
            key = self.provisional_alias(t, cfg, first, peer)
            assert t.choose_one(OP, [other], cfg, [INPUT]) == (other, 2)
        assert not t._provisional_winners and not t._partition_provisional_winners
        self.profile.reset_mock()
        self.block_alias(t, 2)
        visible = {key.file_key: ("AliasRunner", 0)}
        assert t.get_served_configs(OP) == (visible if drop_peer else {})
        before = t.get_served_cache_token(OP)
        if drop_peer:
            del peer
        else:
            del first
        gc.collect()
        assert t.get_served_configs(OP) == ({} if drop_peer else visible)
        assert t.get_served_cache_token(OP) != before

    @pytest.mark.parametrize("interned", [False, True])
    def test_tier1_promotion_clears_stale_provisional_slot_entry(self, interned):
        t, cfg = self.t, TuningConfig()
        first, other, third = AliasRunner(), AliasRunner(), AliasRunner()
        cache = t.profiling_cache
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 4 - tactic
        with autotune(True):
            with t._suppress_managed_publish():
                assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 0)
            k1, provisional = next(iter(cache.items()))
            assert t.choose_one(OP, [other], cfg, [INPUT]) == (other, 0)
            assert not t._provisional_winners
            first.tactics = other.tactics = (0, 2)
            assert t.choose_one(OP, [other], cfg, [INPUT]) == (other, 2)
        assert k1 not in cache and (None, k1) not in t._alias_key_consumers
        k2, winner = next(iter(cache.items()))
        assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 2)
        assert id(first) in cache._hit_consumers[id(winner)][3]
        if interned:
            # Reuse the exact tuple without restoring its former ownership.
            cache[k1] = provisional
            t._record_runner_alias(None, k1, provisional, third)
        else:
            with autotune(True):
                assert t.choose_one(OP, [third], cfg, [INPUT]) == (third, 0)
        first.tactics = other.tactics = (0, 3)
        with autotune(True):
            assert t.choose_one(OP, [other], cfg, [INPUT]) == (other, 3)
        assert k2 not in cache and (None, k2) not in t._alias_key_consumers
        assert t._alias_superseded_status(None, k2, winner) == (False, False)
        assert not t._runner_alias_keys[id(first)][2]
        assert t._alias_key_consumers[None, k1] == {id(third)}

    def test_tier1_promotion_preserves_live_provisional_before_durable_return(self):
        t, cfg, first = self.t, TuningConfig(), AliasRunner()
        with autotune(True):
            replacement = self.provisional_alias(t, cfg, first)
        cache = t.profiling_cache
        key = next(k for k in cache if k != replacement)
        winner = cache[key]
        self.block_alias(t, 2)
        assert t.get_served_configs(OP) == {}
        t._attach_promoted_consumer(None, cache, key, winner, id(first), first)
        assert t._alias_key_consumers[None, replacement] == {id(first)}
        assert t._alias_superseded_status(None, key, winner) == (True, True)
        # A remeasurement can leave the old provisional as the last
        # suppressor even though its tuple is no longer current.
        cache[replacement] = (2, None)
        before = t.get_served_cache_token(OP)
        t._attach_promoted_consumer(None, cache, key, winner, id(first), first)
        assert (None, replacement) not in t._alias_key_consumers
        assert t._alias_superseded_status(None, key, winner) == (False, False)
        assert t.get_served_configs(OP) == {key.file_key: ("AliasRunner", 0)}
        assert t.get_served_cache_token(OP) != before

    def test_tier1_promotion_replaces_stale_durable_without_consumer_membership(self):
        t, cfg, runner = self.t, TuningConfig(), AliasRunner()
        cache = t.profiling_cache
        k1 = t._get_cache_key(OP, runner, (SHAPE,), cfg)
        old = cache[k1] = (0, None)
        t._record_runner_alias(None, k1, old, runner)
        runner.tactics = (0, 2)
        assert t._retire_winner_alias(None, k1, old)
        assert (None, k1) not in t._alias_key_consumers
        k2 = t._get_cache_key(OP, runner, (SHAPE,), cfg)
        winner = cache[k2] = (2, None)
        assert t.choose_one(OP, [runner], cfg, [INPUT]) == (runner, 2)
        cache[k1] = old
        assert t._has_live_alias_consumer(None, k2, winner)
        assert list(t._runner_alias_keys[id(runner)][1].values()) == [(k2, winner)]
        assert (None, k1) not in t._alias_key_consumers

    def test_tier1_warm_choose_one_zero_callback_invariant(self):
        t, cfg, first = self.t, TuningConfig(), AliasRunner()
        with autotune(True):
            assert t.choose_one(OP, [first], cfg, [INPUT])[1] == 0
        winner = next(iter(t.profiling_cache.values()))
        with patch.object(t, "_record_runner_alias", side_effect=AssertionError):
            for _ in range(1000):
                assert t.choose_one(OP, [AliasRunner()], cfg, [INPUT])[1] == 0
        assert len(t._runner_alias_keys) == len(t._alias_key_consumers) == 1
        assert not t._stale_runner_alias_refs
        assert len(t.profiling_cache._hit_consumers[id(winner)][3]) <= 32

    def block_alias(self, tuner, tactic, cls=AliasRunner):
        listing = self.root / "blocklist.json"
        write_json(listing, {"invalid_tactics": {f"{OP}::{cls.__name__}": [tactic]}})
        assert tuner._blocklist.load(str(listing))

    @pytest.mark.parametrize("group", [None, (0, 1)])
    @pytest.mark.parametrize(
        "managed, source",
        [
            (False, "memory"),
            (True, "memory"),
            (False, "loaded"),
            (False, "saved"),
            (True, "promoted"),
            (False, "ranked"),
        ],
    )
    def test_mutated_runner_alias_retired_matches_lookup(self, managed, group, source):
        t, runner, cfg = fresh(managed), AliasRunner(group), TuningConfig()
        key = t._get_cache_key(OP, runner, (SHAPE,), cfg).file_key
        path = str(self.file)
        args = OP, [runner], (SHAPE,), cfg, [INPUT]
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 3 - tactic
        with autotune(True):
            if source == "ranked":
                assert t.rank_tactics(OP, [runner], cfg, [INPUT], k=2)[0] == 0
            else:
                assert t.choose_one(OP, [runner], cfg, [INPUT]) == (runner, 0)
        if source == "saved":
            t.save_configs(path, group=group)
            assert read_tactic(self.file, key) == 0
        elif source == "promoted":
            t = fresh(True)
            assert not t._winner_cache()
            assert t.search_cache(*args) == (True, 0, 0, None)
            assert len(t._winner_cache()) == 1

        runner.tactics = (0, 2)
        with autotune(True):
            if source == "ranked":
                assert t.rank_tactics(OP, [runner], cfg, [INPUT], k=2)[0] == 2
                assert len(t._ranked_cache()) == 1
            else:
                assert t.choose_one(OP, [runner], cfg, [INPUT]) == (runner, 2)
        if source == "loaded":
            old = self.root / "old.json"
            write_json(old, {key: ["AliasRunner", 1]})
            assert t.load_configs(str(old), group=group)
        self.block_alias(t, 2)
        if source == "loaded":
            assert t.search_cache(*args)[:3] == (True, 0, 1)
            assert t.get_served_configs(OP, group=group) == {key: ("AliasRunner", 1)}
        else:
            miss = (False, 0, -1, None)
            assert t.search_cache(*args) == miss
            assert t.get_served_configs(OP, group=group) == {}
            assert (
                t.search_cache(OP, [AliasRunner(group)], (SHAPE,), cfg, [INPUT]) == miss
            )
        assert len(t._winner_cache()) == 1

        if source == "saved":
            t.save_configs(path, group=group)
            assert read_tactic(self.file, key) == 0 and not t._dirty
            self.block_alias(t, 3)
            assert t.search_cache(*args)[:3] == (True, 0, 2)
            assert t.get_served_configs(OP, group=group) == {key: ("AliasRunner", 2)}
            t.save_configs(path, group=group)
            assert read_tactic(self.file, key) == 2 and not t._dirty

    def provisional_alias(self, t, cfg, runner, second=None, *, mutate_peer=False):
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 4 - tactic
        assert t.choose_one(OP, [runner], cfg, [INPUT]) == (runner, 0)
        if second is not None:
            assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                0,
                0,
            )
        runner.tactics = (0, 2)
        if mutate_peer:
            second.tactics = runner.tactics
        with t._suppress_managed_publish():
            assert t.choose_one(OP, [runner], cfg, [INPUT]) == (runner, 2)
        assert len(t._winner_cache()) == 2
        return t._get_cache_key(OP, runner, (SHAPE,), cfg)

    @pytest.mark.parametrize("action", ["return", "gc", "broken_hash"])
    def test_provisional_alias_mutated_peer(self, action):
        t, cfg, first, second = self.t, TuningConfig(), AliasRunner(), AliasRunner()
        with autotune(True):
            key = self.provisional_alias(t, cfg, first, second, mutate_peer=True)
        self.block_alias(t, 2)
        expected = {key.file_key: ("AliasRunner", 0)}
        if action == "broken_hash":
            with patch.object(AliasRunner, "__hash__", None):
                assert t.get_served_configs(OP) == {}
                old = next(k for k in t.profiling_cache if k != key)
                assert not t._has_live_alias_consumer(None, key, t.profiling_cache[key])
                assert t._has_live_alias_consumer(None, old, t.profiling_cache[old])
            return
        assert t.get_served_configs(OP) == {}
        t.save_configs(str(self.file))
        assert read_tactic(self.file, key.file_key) == 0
        if action == "gc":
            self.profile.reset_mock()
            before = t.get_served_cache_token(OP)
            del first
            gc.collect()
            assert t.get_served_cache_token(OP) != before
            assert t.get_served_configs(OP) == expected
            return
        second.tactics = (0,)
        assert t.get_served_configs(OP) == expected
        self.block_alias(t, 3)
        with autotune(True):
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 2)
        assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT])[:3] == (True, 0, 0)

    @pytest.mark.parametrize("tactics", [(0,), (0, 3)])
    def test_provisional_alias_mutate_without_lookup(self, tactics):
        t, cfg, runner = self.t, TuningConfig(), AliasRunner()
        with autotune(True):
            key = self.provisional_alias(t, cfg, runner)
        self.block_alias(t, 2)
        assert t.get_served_configs(OP) == {}
        runner.tactics = tactics
        expected = {key.file_key: ("AliasRunner", 0)}
        assert t.get_served_configs(OP) == (expected if tactics == (0,) else {})
        if tactics != (0,):
            self.profile.reset_mock()
            before = t.get_served_cache_token(OP)
            del runner
            gc.collect()
            assert t.get_served_cache_token(OP) != before
            assert t.get_served_configs(OP) == expected

    def test_alias_mutation_before_retune(self):
        t, cfg, runner = self.t, TuningConfig(), AliasRunner()
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 4 - tactic
        with autotune(True):
            assert t.choose_one(OP, [runner], cfg, [INPUT]) == (runner, 0)
            key = next(iter(t.profiling_cache))
            runner.tactics = (0, 2)
            assert t.get_served_configs(OP) == {key.file_key: ("AliasRunner", 0)}
            assert t.search_cache(OP, [AliasRunner()], (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                0,
                0,
            )
            assert t.choose_one(OP, [runner], cfg, [INPUT]) == (runner, 2)
            assert key not in t.profiling_cache

    def test_alias_retirement_reentrant_hash(self):
        t, runner = self.t, AliasRunner()
        with autotune(True):
            t.choose_one(OP, [runner], TuningConfig(), [INPUT])
        key, winner = next(iter(t.profiling_cache.items()))
        replacement = (2, winner[1])

        def replace_winner(self):
            t.profiling_cache[key] = replacement
            return key.runner_hash + 1

        with t._lock, patch.object(AliasRunner, "__hash__", replace_winner):
            assert not t._retire_winner_alias(None, key, winner)
        assert t.profiling_cache[key] is replacement

    def test_mutated_runner_provisional_preserves_durable_alias(self):
        t, runner, cfg = self.t, AliasRunner(), TuningConfig()
        args = OP, [runner], (SHAPE,), cfg, [INPUT]
        with autotune(True):
            key = self.provisional_alias(t, cfg, runner).file_key
        assert t.search_cache(*args)[:3] == (True, 0, 2)
        assert t.get_served_configs(OP) == {key: ("AliasRunner", 2)}
        self.block_alias(t, 2)
        assert t.search_cache(*args) == (False, 0, -1, None)
        assert t.get_served_configs(OP) == {}
        t.save_configs(str(self.file))
        assert read_tactic(self.file, key) == 0
        reloaded = AutoTuner()
        self.block_alias(reloaded, 2)
        assert reloaded.load_configs(str(self.file))
        assert reloaded.search_cache(*args)[:3] == (True, 0, 0)
        assert reloaded.get_served_configs(OP) == {key: ("AliasRunner", 0)}
        self.block_alias(t, 3)
        with autotune(True):
            assert t.choose_one(OP, [runner], cfg, [INPUT]) == (runner, 2)
        assert len(t.profiling_cache) == 1
        t.save_configs(str(self.file))
        assert read_tactic(self.file, key) == 2

    @pytest.mark.parametrize("replacement", ["shared", "durable", "provisional"])
    def test_provisional_alias_replaced_winner(self, replacement):
        t, cfg, first, second = self.t, TuningConfig(), AliasRunner(), AliasRunner()
        shared = replacement == "shared"
        with autotune(True):
            key = self.provisional_alias(t, cfg, first, second if shared else None)
        original = t.profiling_cache[key]
        second.tactics = first.tactics
        if shared:
            # Both consumers still own the old durable alias before the full run.
            assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                0,
                2,
            )
        runner = first if shared else second
        scope = (
            t._suppress_managed_publish()
            if replacement == "provisional"
            else nullcontext()
        )
        with autotune(True), scope:
            assert t.choose_one(OP, [runner], cfg, [INPUT]) == (runner, 2)
        assert t.profiling_cache[key] is not original
        assert len(t.profiling_cache) == 2
        self.block_alias(t, 2)
        for peer in (first, second):
            assert t.search_cache(OP, [peer], (SHAPE,), cfg, [INPUT]) == (
                False,
                0,
                -1,
                None,
            )
        assert t.get_served_configs(OP) == {}

    @pytest.mark.parametrize("provisional_peer", [False, True])
    def test_provisional_alias_durable_peer_hit(self, provisional_peer):
        t, cfg, first, second = self.t, TuningConfig(), AliasRunner(), AliasRunner()
        with autotune(True):
            key = self.provisional_alias(t, cfg, first).file_key
        if provisional_peer:
            second.tactics = first.tactics
            assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                0,
                2,
            )
            second.tactics = (0,)
        self.block_alias(t, 2)
        assert t.get_served_configs(OP) == {}
        token = t.get_served_cache_token(OP)
        assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT])[:3] == (True, 0, 0)
        assert token != t.get_served_cache_token(OP)
        assert t.get_served_configs(OP) == {key: ("AliasRunner", 0)}
        assert len(t.profiling_cache) == 2

    def hide_aliases(self, *slots):
        """Give each runner a blocked provisional replacement in its own slot."""
        t, cfg = self.t, TuningConfig()
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 4 - tactic
        blocked = {}
        with autotune(True):
            for runner, op, tensor in slots:
                assert t.choose_one(op, [runner], cfg, [tensor]) == (runner, 0)
                runner.tactics = (0, 2)
                with t._suppress_managed_publish():
                    assert t.choose_one(op, [runner], cfg, [tensor]) == (runner, 2)
                blocked[f"{op}::AliasRunner"] = [2]
        self.profile.reset_mock()  # Profiling calls otherwise keep the runners alive.
        listing = self.root / "blocklist.json"
        write_json(listing, {"invalid_tactics": blocked})
        assert t._blocklist.load(str(listing))

    def queue_alias_gc(self, refs):
        with ThreadPoolExecutor(1) as pool, self.t._lock:
            pool.submit(refs.clear).result(timeout=5)
            assert self.t._stale_runner_alias_refs

    @pytest.mark.parametrize("case", ["same_op", "cross_op", "cyclic_gc"])
    def test_dead_peer_alias_invalidates_other_slots(self, case):
        t, cfg, first, second = self.t, TuningConfig(), AliasRunner(), AliasRunner()
        shared = OP + "_shared" if case == "cyclic_gc" else OP
        other = OP if case == "same_op" else OP + "_b"
        with autotune(True):
            assert t.choose_one(shared, [first], cfg, [INPUT]) == (first, 0)
            assert t.search_cache(shared, [second], (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                0,
                0,
            )
        extra = torch.empty((1, 8192), dtype=INPUT.dtype)
        slots = [(second, other, extra)]
        if case == "cyclic_gc":
            # Either callback may discover the other dead peer first.
            slots.append((first, OP, INPUT))
        self.hide_aliases(*slots)
        del slots
        ops = (OP, other) if case == "cyclic_gc" else (other,)
        before = {op: t.get_served_configs(op) for op in ops}
        tokens = {op: t.get_served_cache_token(op) for op in ops}
        if case == "cyclic_gc":
            first.peer, second.peer = second, first
            del first, second
            gc.collect()
        else:
            refs = [second]
            del second
            self.queue_alias_gc(refs)
            del first
        for op in ops:
            assert tokens[op] != t.get_served_cache_token(op)
            served = t.get_served_configs(op)
            assert len(served) == len(before[op]) + 1
            assert set(served.values()) == {("AliasRunner", 0)}
        assert not t._runner_alias_keys and not t._alias_key_consumers

    def test_durable_switch_hides_shared_alias(self):
        t, cfg, first, second = self.t, TuningConfig(), AliasRunner(), AliasRunner()
        third = AliasRunner(tactics=(0, 3))
        # Seed the fallback first so the shared winner takes precedence.
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: 4 - tactic
        with autotune(True):
            assert t.choose_one(OP, [third], cfg, [INPUT]) == (third, 3)
        self.hide_aliases((first, OP, INPUT))
        key = t._get_cache_key(OP, second, (SHAPE,), cfg).file_key
        assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT])[:3] == (True, 0, 0)
        assert t.get_served_configs(OP) == {key: ("AliasRunner", 0)}
        token = t.get_served_cache_token(OP)
        second.tactics = third.tactics
        assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT])[:3] == (True, 0, 3)
        assert len(t.profiling_cache) == 3
        assert t.get_served_configs(OP) == {key: ("AliasRunner", 3)}
        assert token != t.get_served_cache_token(OP)

    @pytest.mark.parametrize("case", ["reenter_with_append", "reenter_empty"])
    def test_alias_drain_reentry(self, case, monkeypatch):
        t, other = self.t, OP + "_b"
        first, second = [AliasRunner()], [AliasRunner()]
        self.hide_aliases((first[0], OP, INPUT), (second[0], other, INPUT))
        token = t.get_served_cache_token(other)
        self.queue_alias_gc(first)
        detach = t._detach_runner_alias_entry

        def reenter(runner_id, entry):
            monkeypatch.setattr(t, "_detach_runner_alias_entry", detach)
            t._drain_stale_runner_alias_refs()
            if case == "reenter_with_append":
                self.queue_alias_gc(second)
                assert len(t._stale_runner_alias_refs) == 2
            else:
                t.clear_cache()
            detach(runner_id, entry)

        monkeypatch.setattr(t, "_detach_runner_alias_entry", reenter)
        assert token != t.get_served_cache_token(other)
        assert not t._stale_runner_alias_refs
        if case == "reenter_with_append":
            assert list(t.get_served_configs(other).values()) == [("AliasRunner", 0)]
        else:
            assert not t.profiling_cache

    def test_alias_drain_retry_after_exception(self):
        t, refs = self.t, [AliasRunner()]
        self.hide_aliases((refs[0], OP, INPUT))
        assert t.get_served_configs(OP) == {}
        token = t.get_served_cache_token(OP)
        self.queue_alias_gc(refs)
        with (
            patch.object(t, "_invalidate_served_configs", side_effect=RuntimeError),
            pytest.raises(RuntimeError),
        ):
            t.get_served_cache_token(OP)
        assert len(t._stale_runner_alias_refs) == 1
        assert token != t.get_served_cache_token(OP)
        assert list(t.get_served_configs(OP).values()) == [("AliasRunner", 0)]
        assert not t._stale_runner_alias_refs and not t._runner_alias_keys

    @pytest.mark.parametrize("action", ["gc", "contended_gc", "share"])
    def test_provisional_alias_shared_consumer(self, action):
        t, cfg, first, second = self.t, TuningConfig(), AliasRunner(), AliasRunner()
        with autotune(True):
            key = self.provisional_alias(t, cfg, first, second).file_key
        self.block_alias(t, 2)
        assert t.search_cache(OP, [first], (SHAPE,), cfg, [INPUT]) == (
            False,
            0,
            -1,
            None,
        )
        assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT])[:3] == (True, 0, 0)
        assert t.get_served_configs(OP) == {key: ("AliasRunner", 0)}
        token = t.get_served_cache_token(OP)
        if action == "gc":
            del second
            gc.collect()
        elif action == "contended_gc":
            refs = [second]
            del second
            with ThreadPoolExecutor(1) as pool, t._lock:
                pool.submit(refs.clear).result(timeout=5)
                assert t._stale_runner_alias_refs
        else:
            self.block_alias(t, 3)
            second.tactics = first.tactics
            token = t.get_served_cache_token(OP)
            assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                0,
                2,
            )
        assert token != t.get_served_cache_token(OP)
        assert not t._stale_runner_alias_refs
        if action == "share":
            self.block_alias(t, 2)
        assert t.get_served_configs(OP) == {}
        t.save_configs(str(self.file))
        assert read_tactic(self.file, key) == 0
        if action == "share":
            token = t.get_served_cache_token(OP)
            first.tactics = (0,)
            assert t.search_cache(OP, [first], (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                0,
                0,
            )
            assert token != t.get_served_cache_token(OP)
            assert len(t.profiling_cache) == 2
            assert t.get_served_configs(OP) == {key: ("AliasRunner", 0)}

    @pytest.mark.parametrize("action", ["pop", "discard", "return", "gc"])
    def test_provisional_alias_restores_durable(self, action):
        t, cfg, runner = self.t, TuningConfig(), AliasRunner()
        with autotune(True):
            key = self.provisional_alias(t, cfg, runner)
        expected = {key.file_key: ("AliasRunner", 0)}
        if action == "return":
            token = t.get_served_cache_token(OP)
            runner.tactics = (0,)
            assert t.search_cache(OP, [runner], (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                0,
                0,
            )
            assert token != t.get_served_cache_token(OP)
            assert key not in t.profiling_cache
            assert t.get_served_configs(OP) == expected
        self.block_alias(t, 2)
        if action != "return":
            assert t.get_served_configs(OP) == {}
        if action == "pop":
            t.profiling_cache.pop(key)
        elif action == "discard":
            t._discard_profile_cache(OP, [runner], (SHAPE,), cfg, [INPUT])
            assert (None, key) not in t._alias_key_consumers
        elif action == "gc":
            self.profile.reset_mock()
            token = t.get_served_cache_token(OP)
            del runner
            gc.collect()
            assert token != t.get_served_cache_token(OP)
            assert t.get_served_configs(OP) == expected
            assert not t._runner_alias_keys and not t._alias_key_consumers
            assert t.search_cache(OP, [AliasRunner()], (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                0,
                0,
            )
        assert t.get_served_configs(OP) == expected

    @pytest.mark.parametrize("persist", [False, True])
    def test_provisional_alias_partition(self, persist):
        t, cfg, first, second = self.t, TuningConfig(), AliasRunner(), AliasRunner()
        policy = MeasurementPolicy(execution_mode="eager")
        with autotune_v2(persistent_cache=persist, measurement_policy=policy):
            key = self.provisional_alias(t, cfg, first, second)
        with autotune_v2("replay", persistent_cache=persist, measurement_policy=policy):
            identity = t._winner_cache_identity()
            assert identity is not None
            second.tactics = first.tactics
            assert t.search_cache(OP, [second], (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                0,
                2,
            )
            assert len(t._winner_cache()) == 2
            assert (
                t._partition_provisional_winners[identity, key]
                is t._winner_cache()[key]
            )
            self.block_alias(t, 2)
            expected = {key.file_key: ("AliasRunner", 0)} if persist else {}
            assert t.get_served_configs(OP) == expected
            hit = t.search_cache(OP, [first], (SHAPE,), cfg, [INPUT])
            assert hit == ((True, 0, 0, None) if persist else (False, 0, -1, None))
            assert t.get_served_configs(OP) == expected
            assert ((identity, key) in t._partition_provisional_winners) != persist
            t.clear_cache()
            assert not t._partition_provisional_winners and not t._alias_key_consumers
            assert not t._runner_alias_keys

    def test_provisional_alias_stale_saved_winner(self):
        t, cfg, runner = self.t, TuningConfig(), AliasRunner()
        path = str(self.file)
        old = t._get_cache_key(OP, runner, (SHAPE,), cfg)
        t._cache_profile_result(old, None, cfg, 1, {})
        t.save_configs(path)
        t.profiling_cache.pop(old)
        with autotune(True):
            key = self.provisional_alias(t, cfg, runner)
        self.block_alias(t, 2)
        assert t._has_stale_saved_winner(path)
        t.save_configs(path)
        assert read_tactic(self.file, key.file_key) == 0
        assert not t._has_stale_saved_winner(path)

    @pytest.mark.parametrize(
        "case",
        [
            "ambient_swap",
            "v1_to_ambient",
            "ambient_detach",
            "reload_detach",
            "provisional_swap",
            "context_scope_ambient_change",
        ],
    )
    def test_transfer_rejects_store_or_partition_change(self, case):
        t, cfg, owner, peer = self.t, TuningConfig(), AliasRunner(), AliasRunner()
        key = t._get_cache_key(OP, owner, (SHAPE,), cfg)
        other = attach(self.root / "b", "context")
        other.publish(key.file_key, "AliasRunner", 99)
        scoped = case == "context_scope_ambient_change"
        if case != "v1_to_ambient":
            attach(self.root / "a")
        with scoped_v2(root=self.root / "ctx") if scoped else nullcontext():
            store = t._active_managed_store
            identity = t._winner_cache_identity()
            t._cache_profile_result(key, None, cfg, 0, {}, runner=owner)
            assert t.search_cache(OP, [peer], (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                0,
                0,
            )
            original_hash = AliasRunner.__hash__
            ran = False

            def switch(runner):
                nonlocal ran
                if runner is peer and not ran:
                    ran = True
                    if case == "reload_detach":
                        autotune_v2_reload()
                    elif case == "ambient_detach":
                        t._managed_cache = None
                    elif scoped:
                        # Simulate another thread's ambient attachment.
                        t._managed_cache = other
                    else:
                        attach(other.root)
                return original_hash(runner)

            with (
                patch.object(AliasRunner, "__hash__", switch),
                t._suppress_managed_publish()
                if case == "provisional_swap"
                else nullcontext(),
            ):
                t._cache_profile_result(key, None, cfg, 2, {}, runner=owner)
            assert ran
            assert (
                other._read_record(other._entry_path(key.file_key), key.file_key).tactic
                == 99
            )
            if store is not None:
                disk = store._read_record(store._entry_path(key.file_key), key.file_key)
                assert disk.tactic == (2 if scoped else 0)
            assert (
                id(peer) in t._alias_key_consumers.get((identity, key), ())
            ) == scoped

    @pytest.mark.parametrize(
        "case",
        [
            "clear_cache",
            "ambient_swap",
            "reload_detach",
            "normal_durable",
            "normal_provisional",
        ],
    )
    def test_rank_tactics_shortlist_requires_publication(self, case):
        t, cfg = self.t, TuningConfig()
        owner, peer = (AliasRunner(tactics=(0, 2)) for _ in range(2))
        if case != "clear_cache":
            attach(self.root / "a")
        key = t._get_cache_key(OP, owner, (SHAPE,), cfg)
        t._cache_profile_result(key, None, cfg, 0, {}, runner=owner)
        assert t.search_cache(OP, [peer], (SHAPE,), cfg, [INPUT])[0]
        ranked = t._ranked_cache()
        original_hash = AliasRunner.__hash__
        transferred = False

        def reenter(runner):
            nonlocal transferred
            if runner is peer and not transferred:
                transferred = True
                if case == "clear_cache":
                    t.clear_cache()
                elif case == "ambient_swap":
                    attach(self.root / "b")
                elif case == "reload_detach":
                    autotune_v2_reload()
            return original_hash(runner)

        provisional = case == "normal_provisional"
        with (
            autotune(True),
            t._suppress_managed_publish() if provisional else nullcontext(),
        ):
            self.profile.side_effect = lambda r, i, tactic, *a, **kw: 4 - tactic
            with patch.object(AliasRunner, "__hash__", reenter):
                assert t.rank_tactics(OP, [owner], cfg, [INPUT], k=2) == [2, 0]
            assert transferred
            published = case in ("normal_durable", "normal_provisional")
            assert (key in ranked) == published
            assert (key in t._ranked_cache()) == published
            assert (key in t._winner_cache()) == published
            if published:
                winner = t._winner_cache()[key]
                assert winner[0] == 2
                assert (
                    t._is_provisional_winner(t._winner_cache_identity(), key, winner)
                    == provisional
                )
            self.profile.reset_mock()
            self.profile.side_effect = lambda r, i, tactic, *a, **kw: tactic
            expected = [2, 0] if published else [0, 2]
            assert t.rank_tactics(OP, [owner], cfg, [INPUT], k=2) == expected
            assert self.profile.call_count == (0 if published else 2)

    @pytest.mark.parametrize(
        "trigger",
        [
            "stale_refs",
            "dead_entries",
            "store_swap_in_snapshot",
            "record_alias_reentry",
            "same_tuple",
        ],
    )
    def test_snapshot_reentrant_publish_preserves_nested_winner(self, trigger):
        t, cfg, peer, owner = self.t, TuningConfig(), AliasRunner(), AliasRunner()
        store = attach(self.root / "a")
        identity, winners = t._winner_cache_identity(), t._winner_cache()
        key = t._get_cache_key(OP, peer, (SHAPE,), cfg)
        # A fresh target skips snapshotting, so the queued callback runs
        # inside _record_runner_alias instead.
        source = (
            replace(key, custom_op="other")
            if trigger == "record_alias_reentry"
            else key
        )
        t._cache_profile_result(source, None, cfg, 0, {"tag": "original"}, runner=peer)
        original = winners[source]
        dead = [AliasRunner()]
        t._record_runner_alias(identity, source, original, dead[0])
        self.queue_alias_gc(dead)
        if trigger == "dead_entries":
            t._stale_runner_alias_refs.clear()
        other = attach(self.root / "b", "context")
        other.publish(key.file_key, "AliasRunner", 99)
        original_hash = AliasRunner.__hash__
        nested, selection = AliasRunner(), {"tag": "nested"}
        ran = False

        def reenter(runner):
            nonlocal ran
            if runner is peer and not ran:
                ran = True
                if trigger == "store_swap_in_snapshot":
                    attach(other.root)
                elif trigger == "same_tuple":
                    # Simulate a nested publication reusing the identical tuple.
                    t._profiling_cache_selections[identity, key] = selection
                else:
                    t._cache_profile_result(key, None, cfg, 7, selection, runner=nested)
            return original_hash(runner)

        with patch.object(AliasRunner, "__hash__", reenter):
            published = t._cache_profile_result(
                key, None, cfg, 2, {"tag": "outer"}, runner=owner
            )
        assert published is False
        assert ran
        assert (
            other._read_record(other._entry_path(key.file_key), key.file_key).tactic
            == 99
        )
        disk = store._read_record(store._entry_path(key.file_key), key.file_key)
        if trigger in ("store_swap_in_snapshot", "same_tuple"):
            assert winners[key] is original and disk.tactic == 0
            assert t._alias_key_consumers[identity, key] == {id(peer)}
        else:
            assert winners[key][0] == disk.tactic == 7
            assert id(nested) in t._alias_key_consumers[identity, key]
            assert id(owner) not in t._alias_key_consumers[identity, key]
        if trigger != "store_swap_in_snapshot":
            assert t._profiling_cache_selections[identity, key] is selection

    def test_workspace_legacy_save_without_deprecation(self):
        with warnings.catch_warnings(), build(self.file, tune_batches=(1,)) as ws:
            warnings.simplefilter("error", DeprecationWarning)
            tune(ws)
        assert read_tactic(self.file) == WIN

    def test_save_refusal_status_cleared_on_exit(self):
        t = self.t
        write_json(self.file, {"_metadata": {"gpu": "other"}})
        assert "different environment" in t._save_configs_with_status(str(self.file))
        assert t._save_local.refusal is None

        def fail(*args, **kwargs):
            t._save_local.refusal = "stale"
            raise PermissionError

        with (
            patch.object(t, "_save_configs", side_effect=fail),
            pytest.raises(PermissionError),
        ):
            t._save_configs_with_status(str(self.file))
        assert t._save_local.refusal is None

    @pytest.mark.parametrize("timing", ["before_enter", "inside_context"])
    def test_autotune_exit_saves_blocklist_alias_fallback(self, timing):
        t, cfg, path = self.t, TuningConfig(), str(self.file)
        first, second = AliasRunner(), AliasRunner(tactics=(2,))
        key = t._get_cache_key(OP, first, (SHAPE,), cfg).file_key
        with autotune(True, cache=path):
            for runner, tactic in ((first, 0), (second, 2)):
                assert t.choose_one(OP, [runner], cfg, [INPUT]) == (runner, tactic)

        def check(tactic, generation):
            assert read_tactic(self.file, key) == tactic and not t._dirty
            assert t._saved_tuned_generations[path][None, key] == generation

        check(2, 2)
        if timing == "before_enter":
            self.block_alias(t, 2)
        with autotune(True, cache=path):
            if timing == "inside_context":
                self.block_alias(t, 2)
            assert not t._dirty
            assert t.get_served_configs(OP) == {key: ("AliasRunner", 0)}
        check(0, 1)
        reloaded = AutoTuner()
        self.block_alias(reloaded, 2)
        assert reloaded.load_configs(path)
        hit = reloaded.search_cache(OP, [first], (SHAPE,), cfg, [INPUT])
        assert hit[:3] == (True, 0, 0)
        with patch.object(t, "_save_configs", wraps=t._save_configs) as save:
            with autotune(True, cache=path):
                pass
            save.assert_not_called()
        check(0, 1)
        self.block_alias(t, 3)
        with autotune(True, cache=path):
            pass
        check(2, 2)

    @pytest.mark.parametrize(
        "case", ["unrelated", "mutated", "replay", "isolation", "dirty_clear"]
    )
    def test_autotune_exit_blocklist_no_spurious_save(self, case):
        t, cfg, path = self.t, TuningConfig(), str(self.file)
        group = (0, 1)
        first, second = AliasRunner(group), AliasRunner(group, (2,))
        key = t._get_cache_key(OP, first, (SHAPE,), cfg).file_key
        with autotune(True):
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 0)
            if case == "mutated":
                second = first
                second.tactics = (2,)
            assert t.choose_one(OP, [second], cfg, [INPUT]) == (second, 2)
        t.save_configs(path, group=group)
        assert read_tactic(self.file, key) == 2 and not t._dirty
        sibling = self.root / "other.json"
        if case in ("isolation", "dirty_clear"):
            other = t._get_cache_key("other", AliasRunner((0, 2)), (SHAPE,), cfg)
            t._cache_profile_result(other, None, cfg, 3, {})
            if case == "isolation":
                t.save_configs(str(sibling), group=(0, 2))
                assert read_tactic(sibling, other.file_key) == 3 and not t._dirty

        self.block_alias(t, 99 if case == "unrelated" else 2)
        if case != "dirty_clear":
            target = str(sibling) if case == "isolation" else path
            with patch.object(t, "_save_configs", wraps=t._save_configs) as save:
                with autotune(case != "replay", cache=target):
                    pass
                save.assert_not_called()
            assert read_tactic(self.file, key) == 2 and not t._dirty
        if case in ("isolation", "dirty_clear"):
            with autotune(True, cache=path):
                if case == "dirty_clear":
                    assert t._dirty
                    t.save_configs(str(sibling))
                    assert read_tactic(sibling, key) == 0 and not t._dirty
            assert read_tactic(self.file, key) == 0 and not t._dirty

    @pytest.mark.parametrize("stale_r0", [False, True])
    @pytest.mark.parametrize("provisional", [False, True])
    def test_winner_switch(self, stale_r0, provisional):
        self.winner_switch(self.root, 0, stale_r0, provisional=provisional)

    def winner_switch(self, root, rank, stale_r0, group=None, provisional=False):
        class Runner0(TunableRunner):
            collective_ranks = (0, 1)
            tactics = (0,)

            def get_tactic_cache_key(self, inputs):
                return self.tactics

            def get_valid_tactics(self, inputs, profile):
                return list(self.tactics)

            def forward(self, inputs, tactic=-1):
                return inputs[0]

        class Runner1(Runner0):
            tactics = (1,)

        op, runners, cfg = "test::switch", [Runner0(), Runner1()], TuningConfig()
        b, shared = (0, 1), root / "shared"
        keys = [self.t._get_cache_key(op, r, (SHAPE,), cfg) for r in runners]
        k0, k1 = (k.file_key for k in keys)
        if not rank:
            policy = ("old",) if stale_r0 else self.t._profiling_policy(cfg)
            attach(shared).publish(
                k0,
                "Runner0",
                0,
                keys[0].key_fields,
                policy,
                candidate_keys=("old_cand",),
            )
        dist.barrier()
        t = fresh()
        store = attach(shared)
        path = store._entry_path(k0)
        original = path.read_bytes()
        args = op, runners, cfg, [INPUT]
        times = {0: 5.0, 1: 1.0, 2: 0.5}
        self.profile.side_effect = lambda r, i, tactic, *a, **kw: times[tactic]

        def check_switch(winner, tactic, loser_key):
            expected = runners[winner], tactic
            with patch(TUNE_GROUP, group), autotune(True):
                assert t.choose_one(*args) == expected
            scope = t._winner_cache_identity(), b
            assert t._group_rejected_file_keys[scope] == {loser_key}
            key = keys[winner]
            assert t.get_served_configs(op, group=b) == {
                key.file_key: (key.runner_class_name, tactic)
            }
            dist.barrier()
            autotune_v2_reload()
            assert t.search_cache(op, runners, (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                winner,
                tactic,
            )
            assert t.choose_one(*args) == expected

        if provisional:
            store.publish(k1, "Runner1", 99, keys[1].key_fields)
            old = store._entry_path(k1).read_bytes()
            times[0] = 0.75
            check_switch(0, 0, k1)
            runners[1].tactics = (1, 2)
            times[1] = 0.25
            with t._suppress_managed_publish(), autotune(True):
                assert t.choose_one(*args) == (runners[1], 1)
            assert store._entry_path(k1).read_bytes() == old
            assert t.search_cache(op, runners, (SHAPE,), cfg, [INPUT])[:3] == (
                True,
                1,
                1,
            )
            assert t.get_served_configs(op, group=b)[k1] == ("Runner1", 1)
            assert k1 in t._group_rejected_file_keys[t._winner_cache_identity(), b]
            autotune_v2_reload()
            assert t.get_served_configs(op, group=b) == {k0: ("Runner0", 0)}
            check_switch(1, 1, k0)
            return

        check_switch(1, 1, k0)
        assert path.read_bytes() == original
        if group is not None:
            # A newly available tactic forces a second complete comparison.
            runners[0].tactics = (0, 2)
            check_switch(0, 2, k1)
            return

        with autotune_v2(
            "replay", cache_root=shared, cache_scope="context", strict_replay=True
        ):
            assert t.choose_one(*args) == (runners[1], 1)
        self.profile.reset_mock()
        with autotune(True):
            assert t.choose_one(*args) == (runners[1], 1)
        self.profile.assert_not_called()
        assert t.get_served_configs(op, group=(0, 2))[k0] == ("Runner0", 0)
        assert path.read_bytes() == original

    @pytest.mark.parametrize("managed", [False, True])
    @pytest.mark.parametrize("group", [None, (0, 1, 2, 3)])
    def test_discard_invalidates_once(self, group, managed):
        t, ranks = self.t, (0, 1, 2, 3)
        write_json(self.file, {KEY: [NAME, OTHER]})
        assert t.load_configs(str(self.file), group=group)
        if managed:
            attach()  # Exclude the legacy record instead of removing it.
        with build(False, group=group) as ws:
            args = OP, [ws._runner], (SHAPE,), PLAN, [INPUT]
            token = t.get_served_cache_token
            unrelated = (token("other"), token("other", ranks))
            sibling = token(OP, (0, 2))
            epoch = t._cache_epoch
            for reject in (False, True):
                before = token(OP, group)
                scoped = token(OP, ranks)
                t._discard_profile_cache(*args, record_group_rejection=reject)
                after = token(OP, group)
                assert after != before and token(OP, ranks) != scoped
                t._discard_profile_cache(*args, record_group_rejection=reject)
                assert token(OP, group) == after
                assert t._cache_epoch == epoch
                assert (token("other"), token("other", ranks)) == unrelated
                if group is not None:
                    assert token(OP, (0, 2)) == sibling

    def test_empty_group_discard(self):
        t = fresh()
        with build(False, group=(0, 1, 2, 3)) as ws:
            before = t.get_served_cache_token(OP, ws.group)
            t._discard_profile_cache(OP, [ws._runner], (SHAPE,), PLAN, [INPUT])
            assert t.get_served_cache_token(OP, ws.group) == before

    def test_group_exclusions(self):
        t, a, b, key = self.t, (0, 1), (0, 2), str(fields(2))
        write_json(self.file, {key: [NAME, OTHER]})
        assert t.load_configs(str(self.file), group=b)
        attach()
        with build(False, group=a) as first, build(False, group=b) as second:
            tune(first)
            for ws, tactic in ((first, WIN), (second, OTHER)):
                assert t.get_served_configs(OP, group=ws.group)[key] == (NAME, tactic)
                assert (
                    t.search_cache(OP, [ws._runner], (SHAPE,), PLAN, [INPUT])[2]
                    == tactic
                )

    @pytest.mark.parametrize(
        "meta_case",
        ["indeterminate_unknown", "missing_key", "non_dict_meta", "software_upgrade"],
    )
    @pytest.mark.parametrize(
        "records",
        [
            {"trtllm_moe_da": {"plan_A": 1}},
            {"empty": {}},
            ["malformed"],
            [],
            123,
            "bad",
            None,
        ],
    )
    @pytest.mark.parametrize("clean_loaded", [False, True])
    def test_scoped_save_refuses_replacing_combined_cache(
        self, monkeypatch, meta_case, records, clean_loaded
    ):
        t, path, group = self.t, str(self.file), (0, 1)
        current = {
            "gpu": "cpu",
            "flashinfer_version": "0.7.0",
            "cudnn_version": "9",
            "cudnn_frontend_version": "1",
        }
        monkeypatch.setattr(
            "flashinfer.autotuner.autotuner._collect_metadata", lambda: current
        )
        metadata = dict(current)
        if meta_case == "indeterminate_unknown":
            metadata["cudnn_version"] = "unknown"
        elif meta_case == "missing_key":
            del metadata["cudnn_frontend_version"]
        elif meta_case == "non_dict_meta":
            metadata = "corrupt"
        else:
            metadata["flashinfer_version"] = "0.6.12"
        plans = {"trtllm_moe_da": {"plan_A": 1}}
        if clean_loaded:
            write_json(self.file, {"_records": plans})
            assert t.load_configs(path)
        with autotune(True):
            t.choose_one(OP, [AliasRunner(group)], TuningConfig(), [INPUT])
        write_json(self.file, {"_metadata": metadata, "_records": records})
        before = self.file.read_bytes()

        def state():
            return (
                t._saved_tuned_generations,
                t._observed_cache_generations,
                t._unobserved_cache_namespaces,
                t._dirty_namespaces,
                t._namespaced_records,
            )

        previous = deepcopy(state())
        with patch("flashinfer.autotuner.autotuner.logger.warning") as warn:
            t.save_configs(path, group=group)
            t.save_configs(path, group=group)
            assert self.file.read_bytes() == before
            warn.assert_called_once()
            assert "group-scoped" in warn.call_args.args[0]
        assert t._dirty and state() == previous
        t.save_configs(path)
        healed = json.loads(self.file.read_text())
        assert healed["_metadata"] == current
        assert healed.get("_records", {}) == (plans if clean_loaded else {})

    def test_scoped_save_combined_controls(self):
        t, group = self.t, (0, 1)
        write_json(self.file, {"_records": {"local": {"plan": 1}}})
        assert t.load_configs(str(self.file))
        with autotune(True):
            t.choose_one(OP, [AliasRunner(group)], TuningConfig(), [INPUT])
        key = next(iter(t.profiling_cache)).file_key
        dst = self.root / "export.json"
        for data in (
            None,
            {"_metadata": {}},
            {"_metadata": {}, "_records": {}},
            {"_metadata": {"gpu": "cpu"}, "_records": {"disk": {"plan": 2}}},
        ):
            if data is not None:
                write_json(dst, data)
            t.save_configs(str(dst), group=group)
            saved = json.loads(dst.read_text())
            assert saved["_metadata"] == {"gpu": "cpu"} and key in saved
            assert saved.get("_records", {}) == (data or {}).get("_records", {})

    @pytest.mark.parametrize("stale", [False, True])
    def test_group_namespaces(self, stale):
        t, a = self.t, (0, 1)
        outer = self.root / "moe.json"
        write_json(self.file, {"_metadata": {"gpu": "stale"}} if stale else {})
        with autotune(True, cache=str(outer)):
            t.publish_namespaced_records("moe", {"v": 1})
            assert t.load_configs(str(self.file), group=a) == (not stale)
            assert t.get_namespaced_records("moe") == {"v": 1}
            assert t._dirty_namespaces == {"moe"}
            write_json(self.file, {"_records": {"moe": {"v": 2}}})
            t.save_configs(str(self.file), group=a)
            assert json.loads(self.file.read_text())["_records"]["moe"] == {"v": 2}
            assert t._dirty_namespaces == {"moe"} and t._dirty
        assert json.loads(outer.read_text())["_records"]["moe"] == {"v": 1}

    @pytest.mark.parametrize("scoped_save", [False, True])
    @pytest.mark.parametrize("load_before_publish", [False, True])
    def test_group_namespace_generationless(self, scoped_save, load_before_publish):
        t, group, path = self.t, (0, 1), str(self.file)
        ns, original = "trtllm_moe_da", {"plan_A": {"id": 1}}
        write_json(self.file, {"_records": {ns: original}})
        assert t.load_configs(path, group=group)
        if scoped_save:
            t.save_configs(path, group=group)
        assert not t.get_namespaced_records(ns)
        if load_before_publish:
            assert t.load_configs(path)
        records = t.get_namespaced_records(ns)
        records["plan_B"] = {"id": 2}
        t.publish_namespaced_records(ns, records)
        if load_before_publish:
            t.save_configs(path)
            assert json.loads(self.file.read_text())["_records"][ns] == {
                **original,
                "plan_B": {"id": 2},
            }
        else:
            before = self.file.read_bytes()
            with pytest.raises(RuntimeError, match="changed|not loaded"):
                t.save_configs(path)
            assert self.file.read_bytes() == before
            assert json.loads(self.file.read_text())["_records"][ns] == original

    @pytest.mark.parametrize("existing", ["new", "tactic", "unrelated", "malformed"])
    def test_first_namespace_publish(self, existing):
        t, ns, records = self.t, "trtllm_moe_da", {"plan_B": {"id": 2}}
        data = {KEY: [NAME, WIN]}
        if existing == "unrelated":
            data["_records"] = {"other": {"v": 1}}
        elif existing == "malformed":
            data["_records"] = []
        if existing != "new":
            write_json(self.file, data)
        t.publish_namespaced_records(ns, records)
        if existing == "malformed":
            before = self.file.read_bytes()
            with pytest.raises(RuntimeError, match="not loaded"):
                t.save_configs(str(self.file))
            assert self.file.read_bytes() == before
            return
        t.save_configs(str(self.file))
        saved = json.loads(self.file.read_text())
        assert saved["_records"] == {**data.get("_records", {}), ns: records}
        if existing != "new":
            assert read_tactic(self.file) == WIN

    @pytest.mark.parametrize("generated", [False, True], ids=["legacy", "generated"])
    @pytest.mark.parametrize(
        "case",
        [
            "group_load",
            "unrelated",
            "loaded",
            "clear",
            "other_load",
            "other_load_export",
            "failed_load",
            "scoped_save",
            "external",
            "other_save",
            "missing_context",
        ],
    )
    def test_tactic_export_does_not_establish_namespace_baseline(self, case, generated):
        t, group, path = self.t, (0, 1), str(self.file)
        other = self.root / "other.json"
        ns, a, b = "trtllm_moe_da", {"plan_A": {"id": 1}}, {"plan_B": {"id": 2}}
        original = {"other_ns": {"v": 1}} if case == "unrelated" else {ns: a}
        write_json(self.file, {KEY: [NAME, WIN], "_records": original})
        if generated:
            AutoTuner().save_configs(path)
            assert json.loads(self.file.read_text())["_generation"]

        def blocked(reason="not loaded"):
            before = self.file.read_bytes()
            with pytest.raises(RuntimeError, match=reason):
                t.save_configs(path)
            assert self.file.read_bytes() == before

        scoped = case in ("group_load", "unrelated")
        assert t.load_configs(path, group=group if scoped else None)
        if case == "clear":
            t.clear_cache()
        elif case in ("other_load", "other_load_export"):
            write_json(other, {})
            assert t.load_configs(str(other))
        elif case == "missing_context":
            with autotune(False, cache=str(other)):
                pass
        elif case == "failed_load":
            write_json(other, {"_records": [], "_generation": "malformed"})
            with pytest.raises(ValueError, match="JSON object"):
                t.load_configs(str(other))
            assert str(other) not in t._observed_cache_generations
        elif case == "external":
            writer = AutoTuner()
            assert writer.load_configs(path)
            original = {ns: {**a, "plan_X": {"id": 9}}}
            writer.publish_namespaced_records(ns, original[ns])
            writer.save_configs(path)

        if case in (
            "group_load",
            "unrelated",
            "loaded",
            "other_load_export",
            "external",
            "scoped_save",
        ):
            # Change the generation even if the destination already had one.
            write_json(other, {str(fields(batch=2)): [NAME, OTHER]})
            assert t.load_configs(str(other), group=group)
            generation = json.loads(self.file.read_text()).get("_generation")
            t.save_configs(path, group=group if case == "scoped_save" else None)
            assert json.loads(self.file.read_text())["_generation"] != generation
        assert json.loads(self.file.read_text())["_records"] == original
        t.publish_namespaced_records(ns, {**t.get_namespaced_records(ns), **b})
        if case in (
            "group_load",
            "other_load_export",
            "external",
            "other_load",
            "missing_context",
        ):
            blocked()
        elif case == "clear":
            blocked("changed" if generated else "not loaded")
        elif case == "unrelated":
            t.save_configs(path)
            assert json.loads(self.file.read_text())["_records"] == {**original, ns: b}
            t.publish_namespaced_records("other_ns", {"v": 2})
            blocked()
        else:
            expected = {**a, **b}
            if case == "other_save":
                t.save_configs(str(other))
                assert json.loads(other.read_text())["_records"] == {ns: expected}
                expected["plan_C"] = {"id": 3}
                t.publish_namespaced_records(
                    ns, {**t.get_namespaced_records(ns), "plan_C": {"id": 3}}
                )
            t.save_configs(path)
            assert json.loads(self.file.read_text())["_records"] == {ns: expected}

    @pytest.mark.parametrize("context", [False, True], ids=["load_b", "context_b"])
    @pytest.mark.parametrize(
        "case",
        [
            "half_a1_tactic",
            "disjoint_then_unloaded_ns",
            "half_a2_soft",
            "half_a2_upgrade",
            "half_a2_soft_malformed",
            "half_a2_upgrade_malformed",
            "half_b_load",
            "half_b_save",
            "overlap",
            "empty_b",
            "external",
            "external_soft",
            "external_upgrade",
            "clean_export",
            "scoped_export",
            "clear_unlinked",
            "clear_unchanged",
        ],
    )
    def test_cross_path_observation_retention(self, monkeypatch, case, context):
        t, path, other = self.t, str(self.file), self.root / "other.json"
        ns, a, b = "trtllm_moe_da", {"plan_A": 1}, {"plan_B": 2}
        current = {"gpu": "cpu", "flashinfer_version": "0.6.13"}
        monkeypatch.setattr(autotuner.autotuner, "_collect_metadata", lambda: current)
        meta = dict(current)
        if "soft" in case:
            meta["gpu"] = "unknown"
        elif "upgrade" in case:
            meta["flashinfer_version"] = "0.6.12"
        data = {"_metadata": meta, "_generation": "G1", KEY: [NAME, WIN]}
        if case.startswith("half_a2") and not context:
            # Also exercise replacement of legacy files without a generation.
            del data["_generation"]
        disjoint = case == "disjoint_then_unloaded_ns"
        if disjoint:
            data["_records"] = {"other_ns": {"v": 1}}
        elif case != "half_a1_tactic":
            data["_records"] = [] if "malformed" in case else {ns: a}
        if case == "half_b_save":
            t.save_configs(path)
            assert json.loads(self.file.read_text())["_generation"]
        else:
            write_json(self.file, data)
            assert t.load_configs(path) == (meta == current)

        write_json(
            other, {"_records": {ns: {"plan_X": 9}}} if case == "overlap" else {}
        )
        if context:
            with autotune(False, cache=str(other)):
                pass
        else:
            assert t.load_configs(str(other))
        if case.startswith("clear_"):
            t.clear_cache()
        if case.startswith("half_b") or case == "clear_unlinked":
            self.file.unlink()
        if case.startswith("external"):
            write_json(self.file, {**data, "_generation": "G2"})
        if case in ("clean_export", "scoped_export"):
            t.save_configs(path, group=(0, 1) if case == "scoped_export" else None)
            exported = json.loads(self.file.read_text())
            assert exported["_generation"] != "G1" and exported["_records"] == {ns: a}

        def stage():
            t.publish_namespaced_records(ns, {**t.get_namespaced_records(ns), **b})

        def blocked(reason):
            before = self.file.read_bytes()
            with pytest.raises(RuntimeError, match=reason):
                t.save_configs(path)
            assert self.file.read_bytes() == before

        stage()
        if case.startswith("half_b"):
            with pytest.raises(RuntimeError, match="disappeared"):
                t.save_configs(path)
            assert not self.file.exists()
        elif case.startswith("external") or case == "clear_unchanged":
            blocked("changed")
        elif case in ("overlap", "empty_b", "clean_export", "scoped_export"):
            blocked("not loaded")
            assert t.load_configs(path)
            stage()
            t.save_configs(path)
            assert json.loads(self.file.read_text())["_records"] == {ns: {**a, **b}}
        else:
            t.save_configs(path)
            saved = json.loads(self.file.read_text())
            assert saved["_metadata"] == current
            assert saved["_records"] == {
                **(data["_records"] if disjoint else {}),
                ns: b,
            }
            if disjoint:
                t.publish_namespaced_records("other_ns", {"v": 2})
                blocked("not loaded")

    @pytest.mark.parametrize("records", [[], "bad", None])
    def test_tactic_export_malformed_namespace(self, records):
        t, path = self.t, str(self.file)
        write_json(self.file, {KEY: [NAME, WIN], "_records": records})
        assert t.load_configs(path, group=(0, 1))
        t.save_configs(path)
        assert json.loads(self.file.read_text())["_records"] == records
        assert read_tactic(self.file) == WIN
        before = self.file.read_bytes()
        t.publish_namespaced_records("trtllm_moe_da", {"plan_B": {"id": 2}})
        with pytest.raises(RuntimeError, match="not loaded"):
            t.save_configs(path)
        assert self.file.read_bytes() == before

    @pytest.mark.parametrize("workspace_first", [False, True])
    @pytest.mark.parametrize("alias", ["same", "directory", "file", "two_tuners"])
    def test_ordered_cache_saves(self, alias, workspace_first):
        t, path, group = self.t, self.file, (0, 1)
        ns = "trtllm_moe_da"
        t.publish_namespaced_records(ns, {"plan": "old"})
        t.save_configs(str(path))
        product = path
        if alias == "directory":
            link = self.root / "alias"
            link.symlink_to(self.root, target_is_directory=True)
            product = link / path.name
        elif alias == "file":
            product = self.root / "alias.json"
            product.symlink_to(path)

        # A different writer's scoped save must invalidate the product baseline.
        t.clear_cache()
        assert t.load_configs(str(product))
        t.publish_namespaced_records(ns, {"plan": "new"})
        workspace = AutoTuner() if alias == "two_tuners" else t
        workspace._group_file_configs[group] = {KEY: (NAME, WIN, None, None)}

        def save_product():
            t.save_configs(str(product))

        def save_workspace():
            workspace.save_configs(str(path), group=group)

        conflict = workspace_first and alias in ("two_tuners", "file")
        first, second = (
            (save_workspace, save_product)
            if workspace_first
            else (save_product, save_workspace)
        )
        if alias == "two_tuners":
            # Independent writers rely on the generation check at read time.
            assert t._lock is not workspace._lock
            first()
        with (
            pytest.raises(RuntimeError, match="changed") if conflict else nullcontext()
        ):
            if alias == "two_tuners":
                second()
            else:
                self.overlap_cache_io(first, second)
        assert read_tactic(path) == WIN
        reloaded = AutoTuner()
        assert reloaded.load_configs(str(path))
        if conflict:
            assert t._dirty and t._dirty_namespaces == {ns}
            assert reloaded.get_namespaced_records(ns) == {"plan": "old"}
            assert alias != "file" or product.is_symlink()
            return
        assert not t._dirty and not t._dirty_namespaces
        assert not product.is_symlink()
        assert json.loads(product.read_text())["_records"][ns] == {"plan": "new"}
        assert reloaded.get_namespaced_records(ns) == {
            "plan": "old" if alias == "file" else "new"
        }
        if alias == "directory":
            t.publish_namespaced_records(ns, {"plan": "third"})
            t.save_configs(str(path))
            assert json.loads(product.read_text())["_records"][ns] == {"plan": "third"}

    @contextmanager
    def waiting_on_tuner(self, second):
        # Signal only after a failed nonblocking acquire. Bound the wait so
        # a lock inversion fails the test instead of hanging the executor.
        lock = self.t._lock
        waiting = threading.Event()

        class TrackedLock:
            acquire = lock.acquire
            release = lock.release

            def __enter__(self):
                if not lock.acquire(blocking=False):
                    waiting.set()
                    assert lock.acquire(timeout=5), "timed out waiting for tuner lock"

            def __exit__(self, *args):
                lock.release()

        with (
            patch.object(self.t, "_lock", TrackedLock()),
            ThreadPoolExecutor(1) as pool,
        ):
            contender = None

            def start():
                nonlocal contender
                contender = pool.submit(second)
                assert waiting.wait(timeout=5)
                assert not contender.done()

            yield start
            contender.result(timeout=5)

    def overlap_cache_io(self, first, second):
        owner = threading.current_thread()
        replace = os.replace
        with self.waiting_on_tuner(second) as start:

            def pause(src, dst):
                if threading.current_thread() is owner:
                    start()
                replace(src, dst)

            with patch.object(os, "replace", pause):
                first()

    @pytest.mark.parametrize("group", [None, (0, 1)], ids=["product", "workspace"])
    @pytest.mark.parametrize("callback", ["load", "context", "save"])
    def test_protocol_callback_with_concurrent_save(self, callback, group):
        t, path = self.t, str(self.file)
        t.save_configs(path)

        def run(context):
            start()
            if callback == "load":
                assert t.load_configs(path)
            elif callback == "context":
                with autotune(False, cache=path):
                    assert not t.is_tuning_mode
            else:
                t.save_configs(path)
            return TuningResult("done")

        with self.waiting_on_tuner(lambda: t.save_configs(path, group=group)) as start:
            assert t.choose_with_protocol(OP, Mock(run=run)) == "done"

    def test_protocol_load_waits_for_replace(self):
        t, path = self.t, str(self.file)
        t.publish_namespaced_records("moe", {"plan": "old"})
        t.save_configs(path)
        t.publish_namespaced_records("moe", {"plan": "new"})

        def run(context):
            assert t.load_configs(path)
            assert t.get_namespaced_records("moe") == {"plan": "new"}
            return TuningResult(None)

        self.overlap_cache_io(
            lambda: t.save_configs(path),
            lambda: t.choose_with_protocol(OP, Mock(run=run)),
        )

    def test_overlapping_cache_load(self):
        t, path = self.t, str(self.file)
        t.publish_namespaced_records("moe", {"plan": "old"})
        t.save_configs(path)
        t.publish_namespaced_records("moe", {"plan": "new"})
        self.overlap_cache_io(
            lambda: t.save_configs(path), lambda: t.load_configs(path)
        )
        assert t.get_namespaced_records("moe") == {"plan": "new"}
        assert (
            t._observed_cache_generations[os.path.realpath(path)]
            == json.loads(self.file.read_text())["_generation"]
        )

    def test_reentrant_cache_save(self):
        t, path = self.t, str(self.file)
        t.publish_namespaced_records("moe", {"plan": "new"})
        replace = os.replace

        def nested_save(src, dst):
            with patch.object(os, "replace", replace):
                t.save_configs(path, group=(0, 1))
            replace(src, dst)

        with patch.object(os, "replace", nested_save):
            t.save_configs(path)
        assert json.loads(self.file.read_text())["_records"]["moe"] == {"plan": "new"}

    @pytest.mark.parametrize("failure", ["replace", "dumps", "fdopen"])
    def test_cache_save_rollback(self, failure):
        t, path = self.t, str(self.file)
        t.save_configs(path)
        t.publish_namespaced_records("moe", {"plan": 1})

        def state():
            return deepcopy(
                (
                    self.file.read_bytes(),
                    t._dirty,
                    t._dirty_namespaces,
                    t._observed_cache_generations,
                    t._unobserved_cache_namespaces,
                )
            )

        before = state()
        error = TypeError if failure == "dumps" else OSError
        with (
            patch.object(tempfile, "mkstemp", wraps=tempfile.mkstemp) as create,
            patch.object(
                json if failure == "dumps" else os, failure, side_effect=error
            ) as fail,
            pytest.raises(error),
        ):
            t.save_configs(path)
        if failure == "dumps":
            create.assert_not_called()
        elif failure == "fdopen":
            with pytest.raises(OSError):
                os.fstat(fail.call_args.args[0])
        assert state() == before and not list(self.root.glob(".autotuner_*.tmp"))
        t.save_configs(path)
        assert json.loads(self.file.read_text())["_records"]["moe"] == {"plan": 1}

    def test_tactic_export_during_namespace_reset(self):
        t, path = self.t, str(self.file)
        write_json(self.file, {"_records": {"moe": {"a": 1}}})
        assert t.load_configs(path)
        replace_file = os.replace

        def reset_after_write(src, dst):
            replace_file(src, dst)
            t.clear_cache()

        with patch.object(os, "replace", reset_after_write):
            t.save_configs(path)
        before = self.file.read_bytes()
        t.publish_namespaced_records("moe", {"b": 2})
        with pytest.raises(RuntimeError, match="changed|not loaded"):
            t.save_configs(path)
        assert self.file.read_bytes() == before

    def test_tactic_export_new_destination(self):
        t, path = self.t, str(self.file)
        t.save_configs(path)
        records = {"plan_B": {"id": 2}}
        t.publish_namespaced_records("trtllm_moe_da", records)
        t.save_configs(path)
        assert json.loads(self.file.read_text())["_records"] == {
            "trtllm_moe_da": records
        }

    def test_group_export(self):
        t, a, b = self.t, (0, 1), (0, 2)
        key, extra = str(fields(2)), str(fields(2, dtype=torch.float16))
        write_json(self.file, {key: [NAME, WIN], extra: [NAME, WIN]})
        assert t.load_configs(str(self.file), group=a)
        write_json(self.file, {key: [NAME, OTHER, POLICY]})
        assert t.load_configs(str(self.file), group=b)
        assert not t.profiling_cache
        t.save_configs(str(self.path))
        assert read_tactic(self.path, key) == OTHER
        assert read_tactic(self.path, extra) == WIN
        scoped = self.root / "a.json"
        t.save_configs(str(scoped), group=a)
        assert read_tactic(scoped, key) == WIN
        # A second writer replaced a record exported by this process.
        write_json(self.path, {key: [NAME, TABLE]})
        t.save_configs(str(self.path))
        assert read_tactic(self.path, key) == TABLE

    @pytest.mark.parametrize("scoped", [False, True])
    def test_group_merge_baseline(self, scoped):
        t, a, b, key = self.t, (0, 1), (0, 2), str(fields(2))
        path = str(self.file)
        # Register B first so an unscoped export selects A's stale record.
        write_json(self.file, {})
        assert t.load_configs(path, group=b)
        write_json(self.file, {key: [NAME, OTHER]})
        assert t.load_configs(path, group=a)
        write_json(self.file, {key: [NAME, WIN]})
        assert t.load_configs(path, group=b)
        group = a if scoped else None
        t.save_configs(str(self.path), group=group)
        assert read_tactic(self.path, key) == OTHER
        assert t.get_served_configs(OP) == {key: (NAME, read_tactic(self.path, key))}
        for _ in range(2):
            t.save_configs(path, group=group)
            assert read_tactic(self.file, key) == WIN
        assert t._group_loaded_file_entries[path, a][key][1] == list(OTHER)
        assert t._group_loaded_file_entries[path, b][key][1] == list(WIN)

    def test_saved_group_merge_baseline(self):
        t, a, b, key = self.t, (0, 1), (0, 2), str(fields(2))
        path = str(self.file)
        tune(build(self.file, group=a))
        assert read_tactic(self.file, key) == WIN
        write_json(self.file, {key: [NAME, OTHER]})
        assert t.load_configs(path, group=b)
        t.save_configs(path, group=a)
        assert read_tactic(self.file, key) == OTHER
        assert t._group_loaded_file_entries[path, a][key][1] == list(WIN)
        assert t._group_loaded_file_entries[path, b][key][1] == list(OTHER)
        t.clear_cache()
        assert not t._group_loaded_file_entries

    @pytest.mark.parametrize("saved", [False, True])
    def test_omitted_winner(self, saved):
        t, a, b = self.t, (0, 1), (0, 2)
        outer = self.root / "outer.json"
        with autotune(True, cache=str(outer)), patch(TUNE_GROUP, a):
            tune(build(False, group=a))
            if saved:
                t.save_configs(str(self.file), group=a)
            other = build(False, group=b, tune_batches=(1,))
            other.tune([2048], tune_group=b)
            t.save_configs(str(self.path), group=b)
            assert t._dirty == (not saved)
        assert outer.exists() == (not saved)
        if not saved:
            assert read_tactic(outer, str(fields(2))) == WIN

    @pytest.mark.parametrize(
        "case",
        [
            "exit_gate_rescues",
            "explicit_scoped_clears",
            "scoped_process_wide",
            "already_saved_elsewhere",
        ],
    )
    def test_shadowed_winner_keeps_dirty(self, case):
        t, a, b, key = self.t, (0, 1), (0, 2), str(fields(2))
        outer, scoped = self.root / "outer.json", self.root / "a.json"
        saved = case == "already_saved_elsewhere"
        if case == "scoped_process_wide":
            a, b, key = object(), (0, 1, 2, 3), KEY
        if saved:
            tune(build(False, group=a))
            t.save_configs(str(scoped), group=a)
            assert read_tactic(scoped, key) == WIN and not t._dirty

        with autotune(True, cache=str(outer)):
            if not saved:
                tune(build(False, group=a))
            self.profile.side_effect = lambda r, i, t, *a, **k: 1 if t == OTHER else 3
            build(False, group=b).tune([4096], tune_group=b)
            group = b if case == "scoped_process_wide" else None
            t.save_configs(str(self.file), group=group)
            assert read_tactic(self.file, key) == OTHER
            assert t._dirty == (not saved)
            if case == "exit_gate_rescues":
                listing = self.root / "blocklist.json"
                write_json(listing, {"invalid_tactics": {f"{OP}::{NAME}": [OTHER]}})
                assert t._blocklist.load(str(listing))
            elif case == "explicit_scoped_clears":
                t.save_configs(str(self.file))
                assert read_tactic(self.file, key) == OTHER and t._dirty

        assert outer.exists() == (not saved)
        if case == "exit_gate_rescues":
            assert read_tactic(outer, key) == WIN and not t._dirty
        elif case == "explicit_scoped_clears":
            assert read_tactic(outer, key) == OTHER and t._dirty
            t.save_configs(str(scoped), group=a)
            assert read_tactic(scoped, key) == WIN and not t._dirty

    @pytest.mark.parametrize(
        "later", ["saved", "disk_conflict", "provisional", "blocklisted"]
    )
    def test_shadowed_winner_later_owner_variants(self, later):
        t, a, b, key = self.t, (0, 1), (0, 2), str(fields(2))
        tune(build(False, group=a))
        self.profile.side_effect = lambda r, i, t, *a, **k: 1 if t == OTHER else 3
        ws = build(False, group=b)
        if later == "provisional":
            result = ws.tune([4096], tune_group=b, repeat=1)
            assert t._provisional_winners
        else:
            result = ws.tune([4096], tune_group=b)
        assert result[4096, 1] == tuning.tactic_to_config(OTHER)
        if later in ("saved", "disk_conflict"):
            t.save_configs(str(self.file), group=b)
            assert read_tactic(self.file, key) == OTHER and t._dirty
            if later == "disk_conflict":
                write_json(self.file, {key: [NAME, TABLE]})
        elif later == "blocklisted":
            listing = self.root / "blocklist.json"
            write_json(listing, {"invalid_tactics": {f"{OP}::{NAME}": [OTHER]}})
            assert t._blocklist.load(str(listing))

        t.save_configs(str(self.file))
        if later == "saved":
            assert read_tactic(self.file, key) == OTHER and t._dirty
            scoped = self.root / "a.json"
            t.save_configs(str(scoped), group=a)
            assert read_tactic(scoped, key) == WIN and not t._dirty
        elif later == "disk_conflict":
            assert read_tactic(self.file, key) == TABLE and t._dirty
        else:
            assert read_tactic(self.file, key) == WIN and not t._dirty

    def test_dirty_clears_for_non_persistable_and_aliases_and_preserves_namespaces(
        self,
    ):
        a, b, key = (0, 1), (0, 2), str(fields(2))
        t = fresh()
        tune(build(False, group=a), repeat=1)
        t.publish_namespaced_records("ns", {"v": 1})
        t.save_configs(str(self.file))
        assert not t._dirty and not t._dirty_namespaces

        t = fresh()
        tune(build(False, group=a))
        listing = self.root / "blocklist.json"
        write_json(listing, {"invalid_tactics": {f"{OP}::{NAME}": [WIN]}})
        assert t._blocklist.load(str(listing))
        t.save_configs(str(self.file))
        assert key not in json.loads(self.file.read_text()) and not t._dirty
        # Loading an empty list would leave the previous restrictions in place.
        write_json(listing, {"invalid_tactics": {f"{OP}::{NAME}": [OTHER]}})
        assert t._blocklist.load(str(listing))
        t.save_configs(str(self.file))
        assert read_tactic(self.file, key) == WIN and not t._dirty

        t = fresh()
        # Identical workspaces normally hash alike. Give each runner its own alias.
        with patch.object(Runner, "__hash__", object.__hash__):
            first, second = build(False, group=a), build(False, group=a)
            tune(first)
            alias = t._get_cache_key(OP, second._runner, (SHAPE,), PLAN, fields(2)[3])
            (original,) = t.profiling_cache
            assert original.file_key == alias.file_key == key
            assert original.runner_hash != alias.runner_hash
            t.profiling_cache[alias] = (OTHER, None)
            t.save_configs(str(self.file))
            assert read_tactic(self.file, key) == OTHER and not t._dirty

        self.file.unlink()
        t = fresh()
        tune(build(False, group=a))
        self.profile.side_effect = lambda r, i, t, *a, **k: 1 if t == OTHER else 3
        build(False, group=b).tune([4096], tune_group=b)
        t.publish_namespaced_records("moe", {"v": 1})
        t.save_configs(str(self.file))
        assert read_tactic(self.file, key) == OTHER
        assert json.loads(self.file.read_text())["_records"]["moe"] == {"v": 1}
        assert not t._dirty_namespaces and t._dirty

    def test_late_blocklist(self):
        t, group = self.t, (0, 1, 2, 3)
        write_json(self.file, {KEY: [NAME, OTHER]})
        assert t.load_configs(str(self.file))
        listing = self.root / "blocklist.json"
        write_json(listing, {"invalid_tactics": {f"{OP}::{NAME}": [OTHER]}})
        assert t._blocklist.load(str(listing))
        runner = build(False, group=group)._runner
        assert not t.search_cache(OP, [runner], (SHAPE,), PLAN, [INPUT])[0]
        assert KEY not in t._file_configs and KEY in t._blocklisted_file_keys
        t.save_configs(str(self.file), group=group)
        assert KEY not in json.loads(self.file.read_text())

    @pytest.mark.parametrize(
        "case",
        [
            "allowed",
            "allowed_over_managed",
            "both_blocked",
            "wrong_runner",
            "policy_mismatch",
            "group_stale_policy_blocked",
            "monkeypatched_is_blocked",
        ],
    )
    def test_late_blocklist_group_fallback(self, case):
        from flashinfer.autotune_cache import ReplayCoverage
        from flashinfer.autotuner.autotuner import _ProfilingCandidates

        t, group = self.t, (0, 1, 2, 3)
        global_file = self.root / "global.json"
        group_file = self.root / "group.json"
        listing = self.root / "blocklist.json"

        global_runner = "OtherRunner" if case == "wrong_runner" else NAME
        global_policy = ["old"] if case == "policy_mismatch" else list(POLICY)
        group_policy = ["old"] if case == "group_stale_policy_blocked" else list(POLICY)
        write_json(global_file, {KEY: [global_runner, WIN, global_policy]})
        write_json(group_file, {KEY: [NAME, OTHER, group_policy]})

        candidates = None
        if case in ("allowed_over_managed", "policy_mismatch"):
            store = attach()
            candidates = (
                _ProfilingCandidates(None, ("cand",))
                if case == "policy_mismatch"
                else None
            )
            store.publish(
                KEY,
                NAME,
                TABLE,
                key_fields=fields(),
                profiling_policy=POLICY,
                candidate_keys=("cand",) if candidates is not None else None,
            )

        assert t.load_configs(str(global_file))
        assert t.load_configs(str(group_file), group=group)

        if case == "monkeypatched_is_blocked":
            t._blocklist.is_blocked = lambda op, r, v: v == OTHER
        else:
            blocked = [OTHER, WIN] if case == "both_blocked" else [OTHER]
            write_json(listing, {"invalid_tactics": {f"{OP}::{NAME}": blocked}})
            assert t._blocklist.load(str(listing))

        runner = build(False, group=group)._runner
        token_before = t.get_served_cache_token(OP, group)
        dirty_before = t._dirty

        if case in ("allowed", "allowed_over_managed", "monkeypatched_is_blocked"):
            assert t.get_served_configs(OP, group=group) == {KEY: (NAME, WIN)}
            hit = t.search_cache(OP, [runner], (SHAPE,), PLAN, [INPUT])
            assert hit[:3] == (True, 0, WIN)
            assert t._file_configs[KEY] == (NAME, WIN)
            if case != "monkeypatched_is_blocked":
                assert KEY not in t._group_file_configs[group]
            if case == "allowed_over_managed":
                assert not t._winner_cache()
            assert t.get_served_configs(OP, group=group) == {KEY: (NAME, WIN)}
            if case == "monkeypatched_is_blocked":
                # Also verify termination when both group and process-wide are
                # blocked via monkeypatched is_blocked (is_loaded == False).
                t._blocklist.is_blocked = lambda op, r, v: v in (OTHER, WIN)
                assert not t.get_served_configs(OP, group=group)
                assert t.search_cache(OP, [runner], (SHAPE,), PLAN, [INPUT]) == (
                    False,
                    0,
                    -1,
                    None,
                )
        elif case in ("both_blocked", "wrong_runner"):
            assert not t.get_served_configs(OP, group=group)
            report = ReplayCoverage()
            with autotune_v2("replay", persistent_cache=False, replay_report=report):
                hit = t.search_cache(OP, [runner], (SHAPE,), PLAN, [INPUT])
            assert hit == (False, 0, -1, None)
            assert KEY not in t._group_file_configs[group]
            if case == "both_blocked":
                assert KEY not in t._file_configs and KEY in t._blocklisted_file_keys
                assert report.records[0]["reasons"] == ("blocklisted_tactic",)
            else:
                assert t._file_configs[KEY] == ("OtherRunner", WIN)
                assert report.records[0]["reasons"] == (
                    "blocklisted_tactic",
                    "runner_mismatch",
                )
            assert not t.get_served_configs(OP, group=group)
        elif case == "policy_mismatch":
            assert t.get_served_configs(OP, group=group) == {KEY: (NAME, WIN)}
            with autotune(True):
                hit = t.search_cache(
                    OP,
                    [runner],
                    (SHAPE,),
                    PLAN,
                    [INPUT],
                    require_profiling_policy=True,
                    profiling_candidates=candidates,
                )
            # Retried process-wide policy mismatch must miss rather than fall
            # through to the shadowed managed-store record.
            assert hit == (False, 0, -1, None)
            assert KEY not in t._group_file_configs[group]
            assert t._file_configs[KEY] == (NAME, WIN)
            # Outside tuning mode, replay serves the process-wide entry.
            assert t.search_cache(OP, [runner], (SHAPE,), PLAN, [INPUT])[:3] == (
                True,
                0,
                WIN,
            )
            assert t.get_served_configs(OP, group=group) == {KEY: (NAME, WIN)}
        elif case == "group_stale_policy_blocked":
            assert t.get_served_configs(OP, group=group) == {KEY: (NAME, WIN)}
            with autotune(True):
                hit = t.search_cache(OP, [runner], (SHAPE,), PLAN, [INPUT])
            assert hit[:3] == (True, 0, WIN)
            assert KEY not in t._group_file_configs[group]
            assert t._file_configs[KEY] == (NAME, WIN)

        assert t.get_served_cache_token(OP, group) == token_before
        assert t._dirty == dirty_before

    def test_precedence(self):
        t = self.t
        attach().publish(KEY, NAME, list(OTHER))
        ws = build()
        digest = ws._cache_digest()
        t._file_configs[KEY] = (NAME, TABLE)
        assert t.get_served_configs(OP)[KEY][1] == TABLE
        assert ws._cache_digest() != digest
        with scoped_v2():
            assert ws._cache_digest() == digest
        ident = t._winner_cache_identity()
        t._excluded_file_keys[ident] = {KEY}
        assert ws._cache_digest() == digest
        t._rejected_file_keys[ident] = {KEY}
        assert not t.get_served_configs(OP)
        t._rejected_file_keys.clear()
        tune(ws)
        t._excluded_file_keys.clear()
        assert t.get_served_configs(OP)[KEY][1] == WIN
        t._blocklist.is_blocked = lambda op, r, v: v == WIN
        assert t.get_served_configs(OP)[KEY][1] == TABLE
        with scoped_v2():
            assert not t.get_served_configs(OP)

    @pytest.mark.parametrize(
        "mode", ["eager", "lazy", "wrong", "invalid", "replace", "retire", "misplaced"]
    )
    def test_records(self, mode):
        store, ws = attach(), build()
        cold = ws._cache_digest()
        assert ws._tune_cache == str(self.path) and not ws._tune_cache_exists
        assert not ws._tuned_configs_loaded and not covers(*SPEC)
        tune(ws)
        assert not self.path.parent.exists() and covers(*SPEC)
        (path,) = store.entries_dir.glob("*.json")
        data = json.loads(path.read_text())
        assert data["key"] == KEY and data["tactic"] == list(WIN)
        digest = ws._cache_digest()
        wrong, foreign = fields(size=40960), str(("gemm", NAME, (), ()))
        if mode == "wrong":
            store.publish(KEY, NAME, list(WIN), key_fields=wrong)
        if mode in ("lazy", "misplaced", "invalid"):
            del data["key_fields"]
            if mode == "invalid":
                data["key_fields"] = {"__tuple__": None}
            write_json(path, data)
        if mode == "misplaced":
            moved = path.rename(store._entry_path(str(wrong)))
            t = fresh(True)
            assert not t.get_served_configs(OP)
            moved.rename(path)
            t.clear_cache()
            assert t.get_served_configs(OP)[KEY] == (NAME, WIN)
            t._active_managed_store.discard(KEY)
            assert not t.get_served_configs(OP)
            return
        hit = mode != "retire"
        readers = []
        if mode in ("replace", "retire"):
            store.publish(KEY, NAME, list(OTHER))
            store.publish(foreign, NAME, list(OTHER))
            readers.append(fresh(True))
            if hit:
                store.publish(KEY, NAME, list(WIN))
            else:
                store.discard(KEY)
        for rank, t in enumerate([*readers, fresh(True)]):
            AutoTuner._instance = t
            dist.get_rank.return_value = rank
            hits = t._active_managed_store._hits
            if mode != "eager":
                assert not hits and not t._managed_decoded
            assert t.get_served_configs(OP) == ({KEY: (NAME, WIN)} if hit else {})
            assert (KEY in hits) == hit and foreign not in hits
            assert not covers(*SPEC[:3], 40960) and covers(*SPEC) == hit
            ws = build()
            expected = digest if hit else cold
            assert ws._cache_digest() == expected
            lookup = t.search_cache(OP, [ws._runner], (SHAPE,), PLAN, [INPUT])
            assert lookup[0] == hit and lookup[2] == (WIN if hit else TABLE)
            assert ws._cache_digest() == expected
            if hit:
                self.replay(ws)
                t.clear_cache()
                assert covers(*SPEC) and ws._cache_digest() == digest

    @pytest.mark.parametrize("level", [logging.ERROR, logging.NOTSET])
    def test_untuned_warning_capture(self, caplog, level):
        # Exercise both helpers without collecting the GPU test module.
        initialized = torch.cuda.is_initialized()
        path = Path(ROOT) / "tests/comm/test_pcie_ipc_all_reduce.py"
        helpers = [
            node
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.FunctionDef)
            and node.name in ("_capture_warning_logs", "_untuned_warnings")
        ]
        namespace = {"logging": logging, "contextmanager": contextmanager}
        exec(compile(ast.Module(helpers, []), str(path), "exec"), namespace)
        capture = namespace["_capture_warning_logs"]
        untuned = namespace["_untuned_warnings"]

        def emit():
            ar.logger.warning("unrelated")
            ar.logger.error("PCIe IPC all-reduce error")
            ar.logger.warning("PCIe IPC all-reduce %s", "warning")

        with caplog.at_level(logging.ERROR):
            for logger in (ar.logger, tuning.logger):
                with caplog.at_level(level, logger=logger.name):
                    handlers = logger.handlers.copy()
                    assert logger.getEffectiveLevel() == logging.ERROR
                    with capture(logger) as records:
                        logger.warning("test %s", "warning")
                        logger.error("test error")
                    assert [r.getMessage() for r in records] == ["test warning"]
                    assert logger.level == level and logger.handlers == handlers
                    with pytest.raises(ValueError), capture(logger):
                        raise ValueError
                    assert logger.level == level and logger.handlers == handlers

            with caplog.at_level(level, logger=ar.logger.name):
                handlers = ar.logger.handlers.copy()
                records = untuned(emit)
                assert [r.getMessage() for r in records] == [
                    "PCIe IPC all-reduce warning"
                ]
                assert ar.logger.level == level and ar.logger.handlers == handlers
                with pytest.raises(ValueError):
                    untuned(Mock(side_effect=ValueError))
                assert ar.logger.level == level and ar.logger.handlers == handlers
        assert torch.cuda.is_initialized() == initialized

    def test_diagnostics(self):
        ws = build(False)
        with patch.object(ar.logger, "warning") as warn:
            for _ in range(2):
                ws._warn_if_untuned()
                ws._warn_stale_tuned_entry(OTHER)
        assert warn.call_count == 2
        untuned, stale = (c.args[0] for c in warn.call_args_list)
        assert "running seed launch configurations" in untuned
        assert "not launchable in this build" in stale
        assert all("in-memory" in m and "None" not in m for m in (untuned, stale))
        dist.all_reduce.side_effect = lambda bounds, **kw: bounds[0].add_(1)
        with patch.object(ar.logger, "warning") as warn:
            ws.tuned_launch_config(INPUT)
        warn.assert_called_once()
        message = warn.call_args.args[0]
        assert "falling back to the seed" in message
        assert "in-memory" in message and "None" not in message

    @pytest.mark.parametrize(
        "size,case",
        [(2, c) for c in ("legacy", "memory", "managed", "failures", "asymmetric")]
        + [(2, "unrelated"), (2, "discard"), (2, "same_store")]
        + [
            (2, c)
            for c in (
                "lookup_tune_search",
                "lookup_tune_sync",
                "lookup_foreign_load",
                "lookup_profile_sync",
                "lookup_prepare",
                "lookup_serving",
                "prepare_ident",
                "prepare_div",
                "prepare_cold_between",
                "prepare_repeated",
                "prepare_empty",
                "prepare_mismatch_shapes",
                "prepare_mismatch_dtype",
                "skipped_hidden",
                "narrow_coverage",
                "missing_group",
                "short_run_managed",
                "short_run_legacy",
                "divergent_warning_error",
                "stale_warning_error",
                "untuned_warning_error",
                "same_key_remeasurement",
                "legacy_divergent_untouched",
                "legacy_lookup_failure",
                "legacy_repair",
                "combined_cache",
                "hard_mismatch",
                "deferred_default",
            )
        ]
        + [(2, "winner_switch"), (2, "winner_switch_stale")]
        + [
            (3, c)
            for c in (
                "overlap",
                "shared_discard",
                "provisional_retired",
                "partial",
                "empty",
                "populated",
                "sequential",
                "unscoped",
            )
        ],
    )
    def test_gloo(self, monkeypatch, request, size, case):
        """Run debug collectives with the real backend and a cold CUDA runtime."""
        if not dist.is_available() or not dist.is_gloo_available():
            pytest.skip("requires Gloo")
        if not WORKER_DIR:
            monkeypatch.delenv("PYTHONPATH", raising=False)
            script = """
import sys
import pytest, torch
assert not torch.cuda.is_initialized()
assert pytest.main(["-q", sys.argv[1], "-k", sys.argv[2]]) == 0
assert not torch.cuda.is_initialized()
"""
            selected = request.node.name
            if case in ("legacy", "overlap"):
                selected += " or eager or lazy"
            cmd = [sys.executable, "-c", script, __file__, selected]
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
            monkeypatch.setenv("TORCH_DISTRIBUTED_DEBUG", "DETAIL")
            monkeypatch.setenv("FI_IPC_TEST_DIR", str(self.root))
            run_rank_workers(self.root, [cmd] * size, timeout=60, cwd=ROOT)
            return
        root, rank = Path(WORKER_DIR), int(os.environ["RANK"])
        assert size == int(os.environ["WORLD_SIZE"])
        url = (root / f"sync{size}").as_uri()
        dist.init_process_group("gloo", init_method=url, rank=rank, world_size=size)
        try:
            if case == "overlap":
                self.overlap(rank)
            elif case.startswith("lookup_"):
                self.lookup_failure(root, rank, case)
            elif case.startswith("prepare_"):
                self.prepare_store_switch(root, rank, case.removeprefix("prepare_"))
            elif case in ("skipped_hidden", "narrow_coverage", "missing_group"):
                self.tuning_warning_error(case, rank)
            elif case in ("short_run_managed", "short_run_legacy"):
                self.short_run(root, rank, managed=case == "short_run_managed")
            elif case in ("stale_warning_error", "untuned_warning_error"):
                self.seed_warning_error(root, rank, stale=case == "stale_warning_error")
            elif case == "divergent_warning_error":
                with warnings.catch_warnings():
                    warnings.simplefilter(
                        "default" if rank else "error", RuntimeWarning
                    )
                    self.divergent_warning_error(root, rank)
            elif case == "same_key_remeasurement":
                with patch(TUNE_GROUP, dist.group.WORLD):
                    self.distributed_remeasurement()
            elif case in (
                "legacy_divergent_untouched",
                "legacy_lookup_failure",
                "legacy_repair",
                "combined_cache",
                "hard_mismatch",
                "deferred_default",
            ):
                self.legacy_file_agreement(root, rank, case)
            elif case == "shared_discard":
                self.shared_store_discard(root, rank)
            elif case == "same_store":
                self.same_store_replay(root, rank)
            elif case == "provisional_retired":
                b = dist.new_group([0, 2])
                _, store, _ = self.shared_store(root, rank, [SHAPE], OTHER)
                if rank != 1:
                    key = str(fields(2))
                    with build(False, group=b) as ws:
                        self.check_retired(
                            ws, key, store._entry_path(key), managed=True
                        )
            elif case in ("winner_switch", "winner_switch_stale"):
                self.winner_switch(
                    root,
                    rank,
                    stale_r0=case == "winner_switch_stale",
                    group=dist.group.WORLD,
                )
            elif case == "partial":
                self.partial_overlap(root, rank)
            elif case == "asymmetric":
                self.asymmetric_prepare(root, rank)
            elif case == "unrelated":
                for managed in (False, True):
                    self.unrelated_tune(rank, managed)
            elif case == "discard":
                for source in ("matching", "mismatched", "file", "alias"):
                    self.asymmetric_discard(root, rank, source)
            elif case == "failures":
                self.allocation_failures(rank)
                self.partial_write(root, rank)
            elif size == 3:
                self.sequential(root, rank, case)
            elif case == "legacy":
                self.transitions(root, rank)
                self.winners(root, rank)
                self.restart(rank)
                self.capture()
                self.save_errors(root, rank)
            else:
                monkeypatch.setenv("FLASHINFER_AUTOTUNE_DIR", str(root / f"v1-{rank}"))
                path = Path(tuning.default_cache_path(size))
                for default in (None, ""):
                    fresh()
                    with scoped_v2(persist=case == "managed"):
                        ws = build(default)
                    with ws:
                        assert ws._tune_cache == str(path) and not path.exists()
                        tune(ws, cache=default)
                        assert path.exists() == (rank == 0)
                        if not rank:
                            assert read_tactic(path, str(fields(size))) == WIN
                            path.unlink()
            dist.barrier()
        finally:
            gc.collect()
            dist.destroy_process_group()

    def sequential(self, root, rank, case):
        a, b, same = (dist.new_group([0, peer]) for peer in (1, 2, 1))
        memory = case in ("sequential", "unscoped")
        path = root / "other.json"
        if not memory and not rank:
            records = {} if case == "empty" else {str(fields(2)): [NAME, WIN]}
            write_json(path, records)
        if rank != 2:
            ws = build(False if memory else root / "first.json", group=a)
            assert self.t.disk_cache_enabled and not self.t.has_managed_store
            if memory:
                tune(ws)
            else:
                with logged_warnings("running seed"):
                    ws.prepare([SHAPE])
            token = self.t.get_served_cache_token(OP, a)
        dist.barrier()
        if rank != 1:
            with build(False if memory else path, group=b) as other:
                assert other._tune_cache_exists == (not memory)
                if case == "populated":
                    assert other.prepare([SHAPE])[SHAPE] == CONFIG
                else:
                    assert not other._tuned_configs_loaded
                    with logged_warnings("seed"):
                        seed = other.prepare([SHAPE])[SHAPE]
                    assert seed == other.launch_config(INPUT)
                self.reduce(other)
                if memory:
                    self.profile.side_effect = [3, 3, 1]
                    other.tune([4096], tune_group=b)
                    assert other.tuned_launch_config(INPUT) == tuning.tactic_to_config(
                        OTHER
                    )
        dist.barrier()
        if rank != 2:
            with ws, no_resolve(ws):
                assert self.t.get_served_cache_token(OP, a) == token
                self.reduce(ws)
            with build(False, group=same) as again:
                assert again._tuned_configs_loaded == memory
                if memory:
                    assert again.prepare([SHAPE])[SHAPE] == CONFIG
                elif case == "populated":
                    with build(path, group=a):
                        assert self.t.get_served_cache_token(OP, a) != token
                        assert again.prepare([SHAPE])[SHAPE] == CONFIG
            if memory:
                # Export only after both groups have finished in-memory replay.
                # Only B's winner reaches disk, even on an unscoped save.
                if not rank:
                    group = None if case == "unscoped" else b
                    self.t.save_configs(str(path), group=group)
                    assert read_tactic(path, str(fields(2))) == OTHER
                dist.barrier(group=a)
                assert self.t.load_configs(str(path), group=a)
                dist.barrier(group=a)
                if not rank:
                    self.t.save_configs(str(path), group=a)
                    assert read_tactic(path, str(fields(2))) == WIN
                    self.t.profiling_cache.clear()
                with pytest.raises(ValueError, match="identical .*digest"):
                    build(False, group=a)

    def reduce(self, ws):
        # Run the public dispatch and replace only the CUDA launch with Gloo.
        def launch(inp, out, config, enable_pdl):
            dist.all_reduce(out.copy_(inp), group=ws.group)

        with patch.object(ws, "_launch", launch), patch.object(ar, "bind_stream"):
            result = ws.all_reduce(torch.full_like(INPUT, ws.rank + 1))
            assert torch.all(result == 3)

    def unrelated_tune(self, rank, managed):
        class PlainUnscopedRunner(TunableRunner):
            def get_valid_tactics(self, inputs, profile):
                return [0]

            def forward(self, inputs, tactic=-1):
                return inputs[0]

        t = fresh(managed)
        with build(False, tune_batches=(1,)) as ws:
            with patch(TUNE_GROUP, ws.group), autotune(True):
                assert ws.prepare([SHAPE])[SHAPE] == CONFIG
            if not rank:
                epoch = t._cache_epoch
                before = t.get_served_cache_token(OP, ws.group)
                op, runner, cfg = (
                    "other::unscoped",
                    PlainUnscopedRunner(),
                    TuningConfig(),
                )
                with autotune(True):
                    assert autotuner.get_autotune_process_group() is None
                    assert t.choose_one(op, [runner], cfg, [INPUT])[1] == 0
                t._discard_profile_cache(op, [runner], (SHAPE,), cfg, [INPUT])
                assert t._cache_epoch == epoch
                assert t.get_served_cache_token(OP, ws.group) == before
            with no_resolve(ws):
                self.reduce(ws)
            dist.barrier()

    def asymmetric_discard(self, root, rank, source):
        t, shape = fresh(), (1, 2048)
        store = None
        if source in ("matching", "mismatched"):
            store = attach(root / f"{source}-{rank}")
        with build(False, tune_batches=(1,)) as ws, patch(TUNE_GROUP, ws.group):
            runner = ws._runner
            probe = torch.empty(shape, dtype=INPUT.dtype)
            args = OP, [runner], (shape,), PLAN, [probe]
            key = t._get_cache_key(
                OP, runner, (shape,), PLAN, runner.get_cache_key_extras([probe])
            )
            # Pre-existing exclusions/rejections must not mask a one-sided change.
            t._discard_profile_cache(*args, record_group_rejection=source == "alias")
            with autotune(True):
                assert ws.prepare([SHAPE])[SHAPE] == CONFIG

            def publish():
                if not rank:
                    policy = POLICY if source == "matching" else ("old",)
                    store.publish(key.file_key, NAME, list(WIN), key.key_fields, policy)

            alias = replace(key, runner_hash=key.runner_hash + 1)
            if store is not None:
                publish()
            elif not rank:
                if source == "file":
                    entries = t._group_file_configs.setdefault(key.collective_ranks, {})
                    entries[key.file_key] = (NAME, WIN, POLICY, None)
                else:
                    t._winner_cache()[alias] = (WIN, None)

            def token():
                return t.get_served_cache_token(OP, ws.group)

            def fail_tune():
                with autotune(True):
                    assert t.choose_one(OP, [runner], PLAN, [probe])[1] == TABLE

            with patch.object(t, "_profile_single_kernel", return_value=float("inf")):
                before = token()
                with autotune(True):
                    hit = t.search_cache(*args, require_profiling_policy=True)[0]
                    assert hit == (not rank and source in ("matching", "file"))
                fail_tune()
                # Only a legacy file removal precedes a separate rejection.
                # Managed records are rejected on the first discard.
                delta = 2 if source == "file" else 1
                assert token()[-3] == before[-3] + delta
                assert alias not in t._winner_cache()
                self.reduce(ws)
                dist.barrier()
                steady = token()
                fail_tune()
                assert token() == steady
                with no_resolve(ws):
                    self.reduce(ws)
                if store is not None:
                    # Republishing a rejected key must not evict warm shapes.
                    publish()
                    with autotune(True):
                        assert ws.prepare([SHAPE, shape])[SHAPE] == CONFIG
                    assert token() == steady
                    assert key.file_key not in t.get_served_configs(OP, group=ws.group)
                    if not rank:
                        assert store.lookup(key.file_key) is not None
                    with no_resolve(ws):
                        self.reduce(ws)
            dist.barrier()

    def shared_store_discard(self, root, rank):
        a, b = (dist.new_group([0, peer]) for peer in (1, 2))
        shapes = (SHAPE, (1, 2048), (1, 1024))
        t, store, expected = self.shared_store(root, rank, shapes)
        token = t.get_served_cache_token
        state = self.store_state(t, store)
        if rank != 2:
            ws_a = build(False, group=a, tune_batches=(1,))
            assert ws_a.prepare([SHAPE])[SHAPE] == CONFIG
            token_a, digest_a = token(OP, a), ws_a._cache_digest()
            assert t.get_served_configs(OP, group=a) == expected
        dist.barrier()
        if rank != 1:
            ws_b = build(False, group=b, tune_batches=(1,))
            assert t.get_served_configs(OP, group=b) == expected
            for shape in shapes:
                probe = torch.empty(shape, dtype=INPUT.dtype)
                before = token(OP, b)
                oom = shape == shapes[-1]
                with (
                    patch(TUNE_GROUP, b),
                    autotune(True, cuda_graph_profile_replays=5),
                    patch.object(
                        t, "_profile_single_kernel", return_value=float("inf")
                    ) as profile,
                    patch.object(
                        t,
                        "_prepare_input_tensors",
                        wraps=t._prepare_input_tensors,
                        side_effect=MemoryError if oom and rank == 2 else None,
                    ) as prepare,
                ):
                    assert t.choose_one(OP, [ws_b._runner], PLAN, [probe])[1] == TABLE
                prepare.assert_called_once()
                assert profile.called == (not oom)
                assert token(OP, b)[-3] == before[-3] + 1
                key = str(fields(2, hidden=shape[1]))
                assert key not in t.get_served_configs(OP, group=b)
                args = OP, [ws_b._runner], (shape,), PLAN, [probe]
                assert not t.search_cache(*args)[0]
                if not oom:
                    assert ws_b.tuned_launch_config(probe) == ws_b.launch_config(probe)
            assert not t.get_served_configs(OP, group=b)
        dist.barrier()
        assert self.store_state(t, store) == state
        if rank != 2:
            assert token(OP, a) == token_a
            assert t.get_served_configs(OP, group=a) == expected
            assert ws_a._cache_digest() == digest_a
            peers = [None, None]
            # Store instance IDs are process-local. Rank 0 also created the seed store.
            shared = (t._winner_cache_identity(), token_a[1:], digest_a)
            dist.all_gather_object(peers, shared, group=a)
            assert peers[0] == peers[1]
            with no_resolve(ws_a):
                assert ws_a.tuned_launch_config(INPUT) == CONFIG
                self.reduce(ws_a)
            assert ws_a.prepare([shapes[1]])[shapes[1]] == CONFIG
            with build(False, group=a, tune_batches=(1,)) as ws_a2:
                assert ws_a2._tuned_configs_loaded and ws_a2._cache_digest() == digest_a
        dist.barrier()
        autotune_v2_reload()
        dist.barrier()
        if rank != 2:
            with ws_a:
                assert t.get_served_configs(OP, group=a) == expected
                assert ws_a.prepare(shapes) == dict.fromkeys(shapes, CONFIG)
        dist.barrier()
        if rank != 1:
            with ws_b:
                assert not t.get_served_configs(OP, group=b)
                self.profile.side_effect = [3, 3, 1]
                other = tuning.tactic_to_config(OTHER)
                assert ws_b.tune([4096], tune_group=b) == {(4096, 1): other}
                assert t.get_served_configs(OP, group=b) == {
                    str(fields(2)): (NAME, OTHER)
                }
                assert ws_b.tuned_launch_config(INPUT) == other
        dist.barrier()
        if rank != 2:
            # A's prepared winners still shadow rank 0's updated store memo.
            served_a = t.get_served_configs(OP, group=a)
            assert served_a == expected
            peers = [None, None]
            dist.all_gather_object(peers, served_a, group=a)
            assert peers[0] == peers[1]
        dist.barrier()
        autotune_v2_reload()
        dist.barrier()
        if rank != 2:
            served_a = t.get_served_configs(OP, group=a)
            assert served_a == {**expected, str(fields(2)): (NAME, OTHER)}
            peers = [None, None]
            dist.all_gather_object(peers, served_a, group=a)
            assert peers[0] == peers[1]

    def overlap(self, rank):
        a, b = (dist.new_group([0, peer]) for peer in (1, 2))
        for managed in (False, True):
            for size in (4096, 8192):
                fresh()
                if managed:
                    attach(self.root / str(size))
                if rank != 2:
                    ws = build(False, group=a)
                    with logged_warnings("running seed"):
                        seed = ws.prepare([SHAPE])
                    with pytest.raises(ValueError, match="tune_group"):
                        ws.tune([4096], tune_group=b)
                dist.barrier()
                if rank != 1:
                    with build(False, group=b, size=size, tune_batches=(1,)) as other:
                        tune(other)
                dist.barrier()
                if rank != 2:
                    with ws, no_resolve(ws):
                        assert ws.prepare([SHAPE]) == seed
                        dist.barrier(group=a)
                dist.barrier()

    def fallback(self, ws, shape=SHAPE, dtype=INPUT.dtype):
        assert not ws._tuned_configs_loaded
        inp = torch.empty(shape, dtype=dtype)
        with logged_warnings("falling back to the seed"):
            assert ws.prepare([shape], dtype=dtype)[shape] == ws.launch_config(inp)
        with no_resolve(ws):
            assert ws.tuned_launch_config(inp) == ws.launch_config(inp)
        assert not ws._tuned_configs_loaded

    def lookup_failure(self, root, rank, case):
        path = root / "lookup.json"
        if not rank:
            write_json(path, {})
        dist.barrier()
        before = path.read_bytes(), path.stat().st_mtime_ns
        with build(path, tune_batches=(1,)) as ws:
            foreign = case == "lookup_foreign_load"
            profile = case == "lookup_profile_sync"
            target, method = self.t, "search_cache"
            if foreign:
                method = "load_configs"
            elif case == "lookup_tune_sync" or profile:
                ws._tuned_cache_token = None
                target, method = ws, "_served_configs"
            original = getattr(target, method)

            def fail_lookup(*args, **kwargs):
                # Let choose_one finish its distributed profiling phase.
                if case == "lookup_tune_search" and self.t.is_tuning_mode:
                    return original(*args, **kwargs)
                raise OSError("rank-1 cache read boom")

            with (
                autotune(True) if foreign or profile else nullcontext(),
                patch(TUNE_GROUP, ws.group) if profile else nullcontext(),
                patch.object(target, method, fail_lookup) if rank else nullcontext(),
                pytest.raises(
                    ValueError,
                    match="resolving tuned launch configuration.*1: .*OSError: rank-1 cache read boom",
                ),
            ):
                if case.startswith("lookup_tune_"):
                    tune(ws)
                elif case == "lookup_prepare":
                    ws.prepare([SHAPE])
                else:
                    ws.tuned_launch_config(INPUT)
            dist.barrier(group=ws.group)
            assert not ws._tuned
            if profile:
                self.profile.assert_called()
            assert (path.read_bytes(), path.stat().st_mtime_ns) == before

    def prepare_store_switch(self, root, rank, case):
        shared = root / "shared"
        store = attach(root / str(rank) if rank else shared)
        tactic = OTHER if rank and case == "div" else WIN
        store.publish(str(fields(2)), NAME, list(tactic))
        with build(False, tune_batches=(1,)) as ws:
            expected = ws.launch_config(INPUT) if case == "div" else CONFIG
            assert ws.prepare([SHAPE]) == {SHAPE: expected}
            if case != "repeated":
                attach(shared)
                token = self.t.get_served_cache_token(OP, ws.group)
                assert (ws._tuned_cache_token != token) == bool(rank)
            if case == "cold_between":
                # Both resolve another shape. Only the switching rank loses SHAPE.
                ws.tuned_launch_config(INPUT[:, :2048])
                assert ((4096, 4096, INPUT.dtype) in ws._tuned) == (rank == 0)

            with (
                patch.object(
                    dist, "all_gather_object", wraps=dist.all_gather_object
                ) as gather,
                patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
            ):
                if case.startswith("mismatch_"):
                    shapes = (
                        [(1, 2048)] if rank and case == "mismatch_shapes" else [SHAPE]
                    )
                    dtype = (
                        torch.float16
                        if rank and case == "mismatch_dtype"
                        else INPUT.dtype
                    )
                    with pytest.raises(
                        ValueError,
                        match="every rank must use identical collective arguments",
                    ) as exc:
                        ws.prepare(shapes, dtype=dtype)
                    mismatch = (
                        {"shapes": [[SHAPE], [(1, 2048)]]}
                        if case == "mismatch_shapes"
                        else {"dtype": [str(INPUT.dtype), str(torch.float16)]}
                    )
                    assert str(exc.value) == (
                        "every rank must use identical collective arguments, "
                        f"but these differ: {mismatch}"
                    )
                    assert (gather.call_count, reduce.call_count) == (1, 0)
                    return
                if case == "empty":
                    assert ws.prepare([]) == {}
                    assert not ws._tuned and ws._tuned_cache_token == token
                    assert (gather.call_count, reduce.call_count) == (1, 0)
                    assert ws.tuned_launch_config(INPUT) == CONFIG
                elif case != "repeated":
                    result = ws.prepare([SHAPE])
                    dist.barrier(group=ws.group)
                    assert result == {SHAPE: CONFIG}
                if case != "repeated":
                    assert (gather.call_count, reduce.call_count) == (1, 1)
                    gather.reset_mock()
                    reduce.reset_mock()
                with no_resolve(ws):
                    assert ws.prepare([SHAPE]) == {SHAPE: CONFIG}
                assert (gather.call_count, reduce.call_count) == (1, 0)

    def tuning_warning_error(self, case, rank):
        size = 4096 * 16 if case == "narrow_coverage" else 4096
        with (
            warnings.catch_warnings(),
            build(False, size=size, tune_batches=(1,)) as ws,
        ):
            warnings.simplefilter("default" if rank else "error", RuntimeWarning)
            if case == "missing_group":
                with (
                    autotune(True),
                    patch.object(tuning.logger, "warning") as warn,
                    patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
                ):
                    for _ in range(2):
                        assert ws.tuned_launch_config(INPUT) == ws.launch_config(INPUT)
                        warn.assert_called_once()
                        assert (
                            "no matching autotune process group"
                            in warn.call_args.args[0]
                        )
                        # Check profiling eligibility and config agreement every time.
                        assert [c.kwargs["op"] for c in reduce.call_args_list] == [
                            dist.ReduceOp.MIN,
                            dist.ReduceOp.MAX,
                        ]
                        reduce.reset_mock()
                self.profile.assert_not_called()
            else:
                skipped = case == "skipped_hidden"
                message = (
                    "measured nothing for hidden" if skipped else "tuning stops at"
                )
                with logged_warnings(message):
                    results = ws.tune([4096, 8192] if skipped else [4096])
                assert results == {(4096, 1): CONFIG}
            dist.barrier(group=ws.group)

    def short_run(self, root, rank, *, managed):
        store = attach(root / str(rank)) if managed else None
        path = root / "shared.json"
        with warnings.catch_warnings(), build(path, tune_batches=(1,)) as ws:
            warnings.simplefilter("default" if rank else "error", RuntimeWarning)
            with short_run_warning(rank):
                # Compare outcomes before either rank can exit on a promoted warning.
                try:
                    result = ws.tune([4096], warmup=1, repeat=1)
                except RuntimeWarning as exc:
                    result = str(exc)
                outcomes = [None, None]
                dist.all_gather_object(outcomes, result, group=ws.group)
                assert outcomes == [{(4096, 1): CONFIG}] * 2, outcomes
            dist.barrier(group=ws.group)
            assert ws.tuned_launch_config(INPUT) == CONFIG
            assert not path.exists()
            if store is not None:
                assert not list(store.entries_dir.glob("*.json"))
                assert store.lookup(str(fields(2))) is None

    def seed_warning_error(self, root, rank, *, stale):
        store = attach(root / str(rank))
        path = root / "shared.json"
        hiddens = (4096, 2048)
        if stale:
            if rank == 0:
                # Both entries exceed the workspace's 128-block limit.
                for hidden in hiddens:
                    store.publish(str(fields(2, hidden=hidden)), NAME, [1, 256, 256])
        else:
            # The managed stores are empty even though the legacy file covers us.
            if rank == 0:
                write_json(path, {str(fields(2)): [NAME, WIN]})
            dist.barrier()
            assert read_tactic(path, str(fields(2))) == WIN

        with warnings.catch_warnings():
            warnings.simplefilter(
                "default" if rank else "error", UserWarning if stale else Warning
            )
            with (
                build(path, tune_batches=(1,)) as ws,
                patch.object(ar.logger, "warning") as warn,
                patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
            ):
                assert not ws._tuned_configs_loaded
                for count, hidden in enumerate(hiddens, 1):
                    inp = torch.empty((1, hidden), dtype=INPUT.dtype)
                    seed = ws.launch_config(inp)
                    assert seed is not None and ws.tuned_launch_config(inp) == seed
                    assert reduce.call_count == count
                    messages = [c.args[0] for c in warn.call_args_list]
                    assert sum(
                        "not launchable in this build" in m for m in messages
                    ) == (1 if stale and rank == 0 else 0)
                    assert (
                        sum("running seed launch configurations" in m for m in messages)
                        == 1
                    )

    def divergent_warning_error(self, root, rank):
        store = attach(root / str(rank))
        local = OTHER if rank else WIN
        ar.create_shared_buffer.return_value = [4096, 8192]
        for hidden in (4096, 2048):
            store.publish(str(fields(2, hidden=hidden)), NAME, list(local))

        with (
            patch.object(
                dist, "all_gather_object", wraps=dist.all_gather_object
            ) as gather,
            patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
            patch.object(dist, "barrier", wraps=dist.barrier) as barrier,
        ):
            with logged_warnings("managed stores differ"):
                ws = build(tune_batches=(1,))
            self.module.dispose.assert_not_called()
            ar.free_shared_buffer.assert_not_called()
            assert (gather.call_count, reduce.call_count, barrier.call_count) == (
                5,
                0,
                1,
            )
            for op in (gather, reduce, barrier):
                op.reset_mock()
            with logged_warnings("managed stores differ"):
                tune(ws)
            assert (gather.call_count, reduce.call_count, barrier.call_count) == (
                5,
                10,
                1,
            )
            served = ws._served_configs()
            assert served[str(fields(2))] == (NAME, WIN)
            assert served[str(fields(2, hidden=2048))] == (NAME, local)

            inp = torch.empty((1, 2048), dtype=INPUT.dtype)
            seed = ws.launch_config(inp)
            reduce.reset_mock()
            with logged_warnings("falling back to the seed"):
                assert ws.tuned_launch_config(inp) == seed
            with no_resolve(ws):
                assert ws.tuned_launch_config(inp) == seed
            reduce.assert_called_once()

        # Exercise the real close/barrier/free ordering with CPU stand-ins.
        def free(ptr):
            assert (root / f"closed-{1 - rank}").exists()

        with (
            patch.object(ar, "free_shared_buffer", cuda_ipc.free_shared_buffer),
            patch.object(cuda_ipc, "cudart", Mock()) as cuda,
        ):
            cuda.cudaIpcCloseMemHandle.side_effect = lambda ptr: (
                root / f"closed-{rank}"
            ).touch()
            cuda.cudaFree.side_effect = free
            ws.destroy()
            cuda.cudaIpcCloseMemHandle.assert_called_once()
            cuda.cudaFree.assert_called_once()
        assert ws._handle is None and ws._ipc_ptrs is None

    def partial_overlap(self, root, rank):
        a, b = (dist.new_group([0, peer]) for peer in (1, 2))
        attach(root / str(rank))
        if rank != 2:
            with build(group=a, tune_batches=(1,)) as ws:
                ws.tune([4096, 2048], tune_group=a)
        dist.barrier()
        if rank != 1:
            with logged_warnings("managed stores differ"):
                ws = build(group=b, tune_batches=(1,))
            with ws:
                self.fallback(ws)
                with logged_warnings("managed stores differ"):
                    tune(ws)
                assert ws.tuned_launch_config(INPUT) == CONFIG
                self.fallback(ws, (1, 2048))

    def partial_write(self, root, rank):
        key, directory = str(fields(2)), root / str(rank)
        fresh()
        store = attach(directory)
        fail = patch(
            "flashinfer.autotune_cache._atomic_write_json", side_effect=OSError
        )
        with (
            build() as ws,
            fail if rank else nullcontext(),
            pytest.raises(ValueError, match="1: .*managed cache write failed"),
        ):
            tune(ws)
        assert store._entry_path(key).exists() == (rank == 0)
        fresh()
        store = attach(directory)
        with logged_warnings("managed stores differ"):
            ws = build()
        with ws:
            self.fallback(ws)
            tune(ws)
            assert ws._tuned_configs_loaded and store._entry_path(key).exists()
        fresh()
        attach(directory)
        with build() as ws:
            assert ws._tuned_configs_loaded and ws.tuned_launch_config(INPUT) == CONFIG

    def distributed_remeasurement(self):
        cfg, first, peer, key = self.serving_peers()
        t = self.t
        original = t.profiling_cache[key]
        with autotune(True, max_candidates=0):
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 0)
        assert t.profiling_cache[key] is not original
        first.tactics = (0, 2)
        with autotune(True):
            assert t.choose_one(OP, [first], cfg, [INPUT]) == (first, 2)
        assert key in t.profiling_cache
        assert t.search_cache(OP, [peer], (SHAPE,), cfg, [INPUT])[:3] == (True, 0, 0)

    def legacy_file_agreement(self, root, rank, case):
        path, key = root / "shared.json", str(fields(2))
        prior = str(fields(2, hidden=2048))
        combined = case == "combined_cache"
        deferred = case == "deferred_default"
        refused = combined or deferred or case == "hard_mismatch"
        repair = case == "legacy_repair"
        if deferred:
            with patch.dict(os.environ, FLASHINFER_AUTOTUNE_DIR=str(root / "rank0")):
                path = Path(tuning.default_cache_path(2))
        if not rank:
            path.parent.mkdir(parents=True, exist_ok=True)
            data = {prior: [NAME, OTHER]}
            if combined:
                data = {
                    "_metadata": {"gpu": "unknown"},
                    "_records": {"moe": {"plan": 1}},
                }
            elif refused:
                data = {"_metadata": {"gpu": "different_gpu"}}
            write_json(path, data)
        dist.barrier()
        before = path.read_bytes(), path.stat().st_mtime_ns
        if deferred:
            with (
                patch.dict(
                    os.environ, FLASHINFER_AUTOTUNE_DIR=str(root / f"rank{rank}")
                ),
                scoped_v2(persist=False),
            ):
                ws = build()
            assert ws._deferred_default and (ws._tune_cache == str(path)) == (rank == 0)
        else:
            ws = build(path)
        with warnings.catch_warnings(), ws:
            if refused:
                warnings.simplefilter("default" if rank else "error", RuntimeWarning)
                reason = "group-scoped" if combined else "different environment"
                for reductions in (10, 6):
                    with (
                        patch.object(
                            dist, "all_gather_object", wraps=dist.all_gather_object
                        ) as gather,
                        patch.object(
                            dist, "all_reduce", wraps=dist.all_reduce
                        ) as reduce,
                        patch.object(dist, "barrier", wraps=dist.barrier) as barrier,
                        patch.object(ar.logger, "warning") as warn,
                    ):
                        tune(ws)
                    warn.assert_called_once()
                    message = warn.call_args.args[0]
                    assert (
                        f"not persisting the tuned configurations to {path}: "
                        in message
                    )
                    assert reason in message and "live in this process" in message
                    assert (
                        gather.call_count,
                        reduce.call_count,
                        barrier.call_count,
                    ) == (6, reductions, 1)
                    assert ws.tuned_launch_config(INPUT) == CONFIG
            elif case == "legacy_lookup_failure":
                allocate = torch.empty
                remaining = 2

                def fail(*args, **kwargs):
                    nonlocal remaining
                    if args and args[-1] == SHAPE:
                        remaining -= 1
                        if not remaining:
                            raise MemoryError("tuned lookup")
                    return allocate(*args, **kwargs)

                with (
                    patch.object(torch, "empty", fail) if rank else nullcontext(),
                    pytest.raises(
                        ValueError, match="preparing tuned lookup.*1: .*MemoryError"
                    ),
                ):
                    tune(ws)
            else:
                write_json(
                    self.file,
                    {key if repair else prior: [NAME, OTHER if rank else WIN]},
                )
                assert self.t.load_configs(str(self.file), group=ws.group)
                if repair:
                    tune(ws)
                else:
                    with pytest.raises(ValueError, match="digest"):
                        tune(ws)
        if not repair:
            assert (path.read_bytes(), path.stat().st_mtime_ns) == before
        if not refused:
            reader = AutoTuner()
            assert reader.load_configs(str(path))
            expected = {prior: (NAME, OTHER)}
            if repair:
                expected[key] = (NAME, WIN)
            assert reader.get_served_configs(OP) == expected

    def allocation_failures(self, rank):
        t, previous = self.t, dist.new_group([0, 1])
        counts = t.warmup, t.repeat
        with build(False) as ws, patch(TUNE_GROUP, previous):
            for stage in ("tuning batches", "tuning inputs", "tuned lookup"):
                name = "randint" if stage == "tuning inputs" else "empty"
                allocate = getattr(torch, name)
                remaining = 2 if stage == "tuned lookup" else 1

                def fail(*args, **kwargs):
                    nonlocal remaining
                    if args and args[-1] == SHAPE:
                        remaining -= 1
                        if not remaining:
                            raise MemoryError(stage)
                    return allocate(*args, **kwargs)

                fault = patch.object(torch, name, fail) if rank else nullcontext()
                with (
                    fault,
                    pytest.raises(
                        ValueError, match=f"preparing {stage}.*1: .*MemoryError"
                    ),
                ):
                    tune(ws, warmup=1, repeat=1)
                assert (t.warmup, t.repeat) == counts
                assert autotuner.get_autotune_process_group() is previous
                dist.barrier()
            tune(ws)

    def asymmetric_prepare(self, root, rank):
        path = root / "shared.json"
        shapes = [(1, 2048), (2, 2048)]
        if not rank:
            key = str((OP, NAME, (shapes[0],), fields(2)[-1]))
            write_json(path, {key: [NAME, WIN, POLICY]})
            autotuner.set_autotune_process_group(dist.group.WORLD)
        dist.barrier()
        with build(path, tune_batches=(1,)) as ws:
            with (
                autotune(True, tuning_buckets=(2, 4), round_up=True),
                logged_warnings("no matching", logger=tuning.logger),
                patch.object(ar.logger, "warning") as caught,
            ):
                assert ws.prepare(shapes) == dict.fromkeys(shapes, CONFIG)
            assert all(
                "different tuned configurations" not in c.args[0]
                for c in caught.call_args_list
            )
            self.profile.assert_not_called()
            with no_resolve(ws):
                for shape in shapes:
                    inp = torch.empty(shape, dtype=INPUT.dtype)
                    assert ws.tuned_launch_config(inp) == CONFIG

    def capture(self):
        a, b = (1, 2048), (2, 2048)
        timing = dist.new_group([0, 1])
        for shapes, retry in (
            ([SHAPE], False),
            ([a, SHAPE], False),
            ([a, b], False),
            ([a, b], True),
        ):
            t = fresh(managed=retry)
            with build(False, tune_batches=(1,)) as ws:
                # If only the second shape yields a winner, the first must
                # replay it instead of keeping its provisional seed.
                fail = patch.object(
                    AutoTuner,
                    "_profile_single_kernel",
                    side_effect=[float("inf")] * 3 + [3, 1, 3],
                )
                with (
                    patch(TUNE_GROUP, timing),
                    autotune(True),
                    fail if retry else nullcontext(),
                ):
                    assert ws.prepare(shapes) == dict.fromkeys(shapes, CONFIG)
                with (
                    patch.object(
                        torch.cuda, "is_current_stream_capturing", lambda: True
                    ),
                    patch.object(t, "_lock", object()),
                    patch.object(dist, "all_reduce", side_effect=AssertionError),
                    patch("builtins.open", side_effect=AssertionError),
                ):
                    for shape in shapes:
                        inp = torch.empty(shape, dtype=INPUT.dtype)
                        assert ws.tuned_launch_config(inp) == CONFIG

    def save_errors(self, root, rank):
        def check(ws, reason, retry, fault=None, **kwargs):
            match = f"saving the tuning cache.*0: .*{reason}"
            with (
                fault or nullcontext(),
                pytest.raises(ValueError, match=match) as caught,
            ):
                tune(ws, **kwargs)
            dist.barrier(group=ws.group)
            errors = [None, None]
            dist.all_gather_object(errors, str(caught.value), group=ws.group)
            assert errors[0] == errors[1]
            tune(ws, cache=retry)
            assert read_tactic(retry, str(fields(2))) == WIN

        invalid, valid = root / "invalid.json", root / "valid.json"
        if not rank:
            invalid.write_bytes(b"\xff")
            AutoTuner().save_configs(str(valid))
        dist.barrier()
        fresh()
        with build(False) as ws:
            check(ws, "UnicodeDecodeError", root / "override.json", cache=invalid)

        # A second writer changes the generation both ranks loaded.
        t = fresh()
        assert t.load_configs(str(valid))
        with build(valid) as ws:
            t.publish_namespaced_records("test", {"value": 1})
            dist.barrier()
            if not rank:
                writer = AutoTuner()
                assert writer.load_configs(str(valid))
                writer.publish_namespaced_records("test", {"value": 2})
                writer.save_configs(str(valid))
            dist.barrier()
            tune(ws)
            assert t.get_namespaced_records("test") == {"value": 1}
            assert t._dirty_namespaces == {"test"}
            assert json.loads(valid.read_text())["_records"]["test"] == {"value": 2}
            with pytest.raises(RuntimeError, match="changed"):
                t.save_configs(str(valid))

        for mode in ("bare", "memory", "scoped"):
            t = fresh()
            ctx = scoped_v2(persist=mode == "scoped")
            with nullcontext() if mode == "bare" else ctx:
                ws = build(
                    root / "blocked" / "test.json" if mode == "bare" else invalid
                )
            with ws:
                for obj, name in ((os, "makedirs"), (t, "_save_configs")):
                    fault = patch.object(obj, name, side_effect=PermissionError(name))
                    check(ws, name, root / mode / f"{name}.json", fault)
                if mode != "bare":
                    tune(ws, cache=False)
                    dist.barrier()
                    check(ws, "UnicodeDecodeError", root / mode / "retry.json")

    def same_store_replay(self, root, rank):
        def check_warm():
            assert before == t.get_served_cache_token(OP, ws.group)
            with no_resolve(ws):
                self.reduce(ws)
            with (
                no_resolve(ws),
                patch.object(torch.cuda, "is_current_stream_capturing", lambda: True),
                patch.object(t, "_lock", object()),
            ):
                assert ws.tuned_launch_config(INPUT) == CONFIG

        for policy in (None, MeasurementPolicy(execution_mode="eager")):
            t, store, _ = self.shared_store(root, rank, [SHAPE], policy=policy)
            with build(False, tune_batches=(1,)) as ws:
                assert ws.prepare([SHAPE])[SHAPE] == CONFIG
                before = t.get_served_cache_token(OP, ws.group)
                replay = autotune_v2(
                    "replay", cache_root=store.root, measurement_policy=policy
                )
                with replay if not rank else nullcontext():
                    check_warm()
                check_warm()

    def transitions(self, root, rank):
        t, path = self.t, self.file

        def prepare():
            # A one-sided hot hit would pair the other rank's reduction with this barrier.
            assert ws.prepare([SHAPE])[SHAPE] == tuning.tactic_to_config((0, 16, 128))
            dist.barrier()

        with build(False) as ws:
            assert not ws._tuned_configs_loaded
            write_json(path, {str(fields(2)): [NAME, WIN]})
            assert t.load_configs(str(path))
            assert ws.prepare([SHAPE])[SHAPE] == CONFIG
            assert ws._tuned_configs_loaded
            t.clear_cache()
            with logged_warnings("running seed"):
                prepare()
            assert not ws._tuned_configs_loaded
            assert t.load_configs(str(path)) and ws.prepare([SHAPE])[SHAPE] == CONFIG
            t.clear_cache()
            prepare()
            write_json(path, {"_metadata": {"gpu": "stale"}} if rank else {})
            assert t.load_configs(str(path)) == (rank == 0)
            prepare()
            path.unlink()
            a, b = root / "A", root / "B"
            if not rank:
                path.write_text("{}")
            for store in (None, b if rank else a):
                if store:
                    attach(store)
                    prepare()
                with autotune(False, cache=str(path)):
                    pass
                prepare()
            with scoped_v2(root=a):
                prepare()
            prepare()
            # Only rank 1 switches stores. Finalize on both ranks before serving.
            attach(a)
            autotune_v2_reload()
            prepare()
            attach(root / "C")
            prepare()
        for setup_thread in (False, True):
            fresh()
            with ThreadPoolExecutor(1) as pool, ThreadPoolExecutor(1) as new:
                if setup_thread and rank:
                    pool.submit(attach, a).result()
                else:
                    attach(a)
                    if rank:
                        pool.submit(attach, b, "context").result()
                with build() as ws, logged_warnings("running seed"):
                    prepare()
                    with no_resolve(ws):
                        (new if setup_thread else pool).submit(prepare).result()

    def winners(self, root, rank):
        t, path = fresh(), root / "after.json"
        with autotune_v2("replay", persistent_cache=False):
            ws = build(path, tune_batches=(1,))
        with ws:
            tune(ws, cache=False)
            assert not path.exists()
            tune(ws)
            assert path.exists()
            # Both shapes map to batch 1, but the workspace caches each separately.
            a, b = (1, 2048), (2, 2048)
            attach(self.root / "buckets").publish(str(fields(2)), NAME, list(WIN))
            seed = ws.prepare([a])
            assert seed[a] != CONFIG
            if not rank:
                with autotune(True):
                    assert t.choose_one("other", [ws._runner], PLAN, [INPUT])[1] == WIN
                assert t.search_cache(OP, [ws._runner], (SHAPE,), PLAN, [INPUT])[0]
            with no_resolve(ws):
                assert ws.prepare([a]) == seed
                dist.barrier()
            with patch(TUNE_GROUP, ws.group), autotune(True):
                assert ws.prepare([b])[b] == CONFIG
            assert ws.prepare([a])[a] == CONFIG

            # Retire the shared bucket through b without publishing a replacement.
            before = t.get_served_cache_token(OP, ws.group)
            sibling = t.get_served_cache_token(OP, (0, 2))
            with (
                patch(TUNE_GROUP, ws.group),
                autotune(True, cuda_graph_profile_replays=5),
                patch.object(
                    t, "_profile_single_kernel", return_value=float("inf")
                ) as failed,
                patch.object(t, "_cache_profile_result", side_effect=AssertionError),
            ):
                probe = torch.empty(b, dtype=INPUT.dtype)
                assert t.choose_one(OP, [ws._runner], PLAN, [probe])[1] == TABLE
                assert failed.called
            assert t.get_served_cache_token(OP, ws.group) != before
            assert t.get_served_cache_token(OP, (0, 2)) == sibling
            assert ws.tuned_launch_config(probe[:1]) == seed[a]
            dist.barrier()

    def restart(self, rank):
        t, key = fresh(), str(fields(2))
        write_json(self.file, {} if rank else {key: [NAME, WIN, POLICY]})
        assert t.load_configs(str(self.file))
        store = attach()
        if rank:
            store.publish(
                key, NAME, list(WIN), key_fields=fields(2), profiling_policy=POLICY
            )
        with build() as ws:
            self.profile.reset_mock()
            tune(ws)
            assert self.profile.called
            digest = ws._cache_digest()
        t.clear_cache()
        with build() as ws:
            assert ws._tuned_configs_loaded and ws._cache_digest() == digest
            assert ws.prepare([SHAPE])[SHAPE] == CONFIG
            store.publish(key, NAME, list(OTHER if rank else WIN))
            t.clear_cache()
            with logged_warnings("managed stores differ"):
                restarted = build()
            with restarted:
                self.fallback(restarted)
                with (
                    autotune(False, skip_ops={OP}),
                    logged_warnings(
                        "falling back to the seed", "managed stores differ"
                    ),
                ):
                    restarted.tune([4096], tune_group=restarted.group)
                assert not restarted._tuned_configs_loaded
            tune(ws)
            assert ws._cache_digest() == digest
            fp16 = str(fields(2, dtype=torch.float16))
            write_json(self.file, {fp16: [NAME, OTHER if rank else WIN]})
            assert t.load_configs(str(self.file))
            with logged_warnings("managed stores differ"):
                tune(ws)
            self.fallback(ws, dtype=torch.float16)
            # Corruption of a covered bucket is still fatal on every rank.
            served = ws._served_configs()
            if rank:
                served[key] = (NAME, OTHER)
            with (
                patch.object(ws, "_served_configs", return_value=served),
                pytest.raises(ValueError, match="covered buckets"),
            ):
                tune(ws)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
