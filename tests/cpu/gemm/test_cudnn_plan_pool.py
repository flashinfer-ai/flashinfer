"""CPU tests for the cuDNN plan-build worker pool, driven by fake workers."""

import os
import pathlib
import sys
import textwrap
import time

import pytest

import flashinfer
import flashinfer.gemm._cudnn_plan_pool as pool_mod
from flashinfer.autotuner._resources import tuning_resources_scope
from flashinfer.gemm._cudnn_plan_build import Bf16OverrideGraphSpec

BUILD_MODULE = (
    pathlib.Path(flashinfer.__file__).parent / "gemm" / "_cudnn_plan_build.py"
).resolve()

SPEC = Bf16OverrideGraphSpec(
    batch=1,
    n=64,
    k=64,
    o_type=9,
    bias=False,
    cache_m=8,
    is_a_k_major=True,
    is_b_k_major=True,
    uid_a=0,
    uid_b=1,
    uid_bias=2,
    uid_o=3,
)
CANDIDATES = [(7, ((1, 2),)), (0, ()), (7, ((1, 3),))]

FAKE_WORKER = textwrap.dedent(
    """
    import importlib.util, os, sys, time
    spec = importlib.util.spec_from_file_location("b", {module!r})
    b = importlib.util.module_from_spec(spec)
    sys.modules["b"] = b
    spec.loader.exec_module(b)
    mode = sys.argv[1]
    candidates = {candidates!r}
    while True:
        req = b.read_frame(sys.stdin.buffer)
        if req is None:
            break
        if mode == "exit":
            sys.exit(3)
        if mode == "stderr_exit":
            sys.stderr.write("x" * 65536 + "\\nModuleNotFoundError: No module named 'cudnn'\\n")
            sys.stderr.flush()
            sys.exit(1)
        if mode == "sleep":
            time.sleep(30)
        if mode == "garbage":
            sys.stdout.buffer.write(b"\\x05" + b"\\x00" * 7 + b"junk!")
            sys.stdout.buffer.flush()
            continue
        i, w = req["shard"]
        mine = list(candidates)
        if mode == "mismatch" and i == 1:
            mine = mine[:-1]
        plans = [
            (idx, tac, f"blob{{idx}}".encode())
            for idx, tac in enumerate(mine)
            if idx % w == i
        ]
        if mode == "partial" and i == 0:
            plans = plans[1:]
        if mode == "none":
            plans = []
        build_here = []
        if mode == "inproc" and i == 0:
            plans = plans[1:]
            build_here = [0]
        if mode == "badinproc":
            build_here = [99]
        if mode == "badindex":
            plans = [(99, mine[0], b"x")]
        rid = req.get("request_id")
        if mode == "wrongid" and rid is not None:
            rid += 1
        b.write_frame(sys.stdout.buffer, {{
            "request_id": rid,
            "device_index": req["device_index"],
            "candidates": mine,
            "plans": plans,
            "in_process": build_here,
            "error": None,
            "seen": {{"device_index": req["device_index"],
                      "visible": os.environ.get("CUDA_VISIBLE_DEVICES")}},
        }})
    """
)


@pytest.fixture
def fake_cmd(tmp_path, monkeypatch):
    # Fake workers need no GPU, but the pool maps device 0 through
    # CUDA_VISIBLE_DEVICES; a synthetic device keeps these tests independent of
    # how a CPU-only job sets it (an empty value hides every device).
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    script = tmp_path / "fake_worker.py"
    script.write_text(
        FAKE_WORKER.format(module=str(BUILD_MODULE), candidates=CANDIDATES)
    )
    return lambda mode: [sys.executable, "-I", str(script), mode]


@pytest.fixture(autouse=True)
def _fresh_module_state(monkeypatch):
    monkeypatch.setattr(pool_mod, "_disabled", False)
    monkeypatch.setattr(pool_mod, "_warned_env_values", set())


def _scoped_pool(monkeypatch, fake_cmd, mode, workers="2"):
    """The tuning scope's pool, driven by fake workers; call inside a scope."""
    monkeypatch.setenv(pool_mod.ENV_VAR, workers)
    monkeypatch.setattr(pool_mod.os, "cpu_count", lambda: 8)
    pool = pool_mod.get_cudnn_plan_build_pool()
    assert pool is not None
    pool._worker_cmd = fake_cmd(mode)
    return pool


def _pool(fake_cmd, mode, workers=2, timeout_s=10.0):
    pool = pool_mod.CudnnPlanBuildPool(
        workers, timeout_s=timeout_s, worker_cmd=fake_cmd(mode)
    )
    return pool


def test_results_are_reassembled_in_candidate_order(fake_cmd):
    pool = _pool(fake_cmd, "ok")
    try:
        result = pool.build(SPEC, device_index=0, heur_modes=[0, 2])
    finally:
        pool.shutdown()
    assert result == (
        CANDIDATES,
        [(tac, f"blob{i}".encode()) for i, tac in enumerate(CANDIDATES)],
        [],
    )


def test_mismatched_candidates_fall_back(fake_cmd):
    pool = _pool(fake_cmd, "mismatch")
    try:
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is None
        assert pool.broken
    finally:
        pool.shutdown()


def test_worker_exit_falls_back_and_stays_off(fake_cmd):
    pool = _pool(fake_cmd, "exit")
    try:
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is None
        start = time.monotonic()
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is None
        assert time.monotonic() - start < 0.5
    finally:
        pool.shutdown()


def test_worker_timeout_kills_process(fake_cmd):
    pool = _pool(fake_cmd, "sleep", workers=1, timeout_s=0.5)
    try:
        start = time.monotonic()
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is None
        assert time.monotonic() - start < 5
        assert all(p.poll() is not None for p in pool._all_processes())
    finally:
        pool.shutdown()


def test_request_carries_device_index_and_pins_the_device(fake_cmd, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    pool = _pool(fake_cmd, "ok", workers=1)
    try:
        assert pool.build(SPEC, device_index=1, heur_modes=[0]) is not None
        seen = pool.last_responses[0]["seen"]
    finally:
        pool.shutdown()
    assert seen == {"device_index": 1, "visible": "6"}


def test_shutdown_terminates_workers(fake_cmd):
    pool = _pool(fake_cmd, "ok")
    assert pool.build(SPEC, device_index=0, heur_modes=[0]) is not None
    procs = pool._all_processes()
    assert procs and all(p.poll() is None for p in procs)
    pool.shutdown()
    assert all(p.poll() is not None for p in procs)


@pytest.mark.parametrize(
    "value, workers, warns",
    [
        ("0", None, False),
        ("", None, False),
        ("two", None, True),
        ("-1", None, True),
        ("2", 2, False),
    ],
)
def test_env_parsing(monkeypatch, caplog, value, workers, warns):
    monkeypatch.setenv("FLASHINFER_CUDNN_PLAN_BUILD_WORKERS", value)
    # The CPU cap has its own test; keep it out of parsing on small runners.
    monkeypatch.setattr(pool_mod.os, "cpu_count", lambda: 8)
    with caplog.at_level("WARNING"), tuning_resources_scope():
        pool = pool_mod.get_cudnn_plan_build_pool()
        assert (pool.num_workers if pool else None) == workers
    assert ("FLASHINFER_CUDNN_PLAN_BUILD_WORKERS" in caplog.text) == warns


@pytest.mark.parametrize("mode", ["garbage", "badindex", "none", "badinproc"])
def test_malformed_or_empty_results_fall_back(fake_cmd, mode):
    pool = _pool(fake_cmd, mode)
    try:
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is None
        assert pool.broken
    finally:
        pool.shutdown()


def test_disable_turns_the_pool_off(fake_cmd):
    pool = _pool(fake_cmd, "ok")
    try:
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is not None
        procs = pool._all_processes()
        pool.disable("deserialize failed")
        assert pool.broken
        assert all(p.poll() is not None for p in procs)
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is None
    finally:
        pool.shutdown()


def test_worker_count_is_capped_at_cpu_count(monkeypatch, caplog):
    monkeypatch.setenv("FLASHINFER_CUDNN_PLAN_BUILD_WORKERS", "100000")
    monkeypatch.setattr(pool_mod.os, "cpu_count", lambda: 6)
    with caplog.at_level("WARNING"), tuning_resources_scope():
        pool = pool_mod.get_cudnn_plan_build_pool()
        assert pool.num_workers == 6
    assert "FLASHINFER_CUDNN_PLAN_BUILD_WORKERS" in caplog.text


@pytest.mark.parametrize("where", ["write_frame", "_read_frame"])
def test_interrupt_kills_pool_and_propagates(fake_cmd, monkeypatch, where):
    # An interrupt between sending requests and reading every reply would
    # leave replies queued for the next build (stale plans for a new shape).
    pool = _pool(fake_cmd, "ok")
    try:
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is not None
        procs = pool._all_processes()

        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(pool_mod, where, interrupt)
        with pytest.raises(KeyboardInterrupt):
            pool.build(SPEC, device_index=0, heur_modes=[0])
        assert pool.broken
        assert all(p.poll() is not None for p in procs)
        monkeypatch.undo()
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is None
    finally:
        pool.shutdown()


def test_reply_for_another_request_falls_back(fake_cmd):
    pool = _pool(fake_cmd, "wrongid")
    try:
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is None
        assert pool.broken
    finally:
        pool.shutdown()


def test_unbuilt_plans_keep_their_candidates(fake_cmd):
    # In-process enumeration lists a candidate whose plan fails to build (it
    # then fails at profiling); the pool must list it too, and stay on.
    pool = _pool(fake_cmd, "partial")
    try:
        candidates, built, build_here = pool.build(SPEC, device_index=0, heur_modes=[0])
        assert not pool.broken
    finally:
        pool.shutdown()
    assert candidates == CANDIDATES
    assert built == [(CANDIDATES[i], f"blob{i}".encode()) for i in (1, 2)]
    assert build_here == []


def test_worker_stderr_tail_is_logged(fake_cmd, caplog):
    # A worker that cannot start (e.g. cudnn not importable under ``-I``) must
    # say why; more than a pipe buffer of output must not block it either.
    pool = _pool(fake_cmd, "stderr_exit")
    try:
        with caplog.at_level("WARNING"):
            assert pool.build(SPEC, device_index=0, heur_modes=[0]) is None
    finally:
        pool.shutdown()
    assert "No module named 'cudnn'" in caplog.text
    assert "x" * 4096 not in caplog.text


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_child_leaves_parent_workers(fake_cmd):
    # A child forked during tuning inherits the pool; it must not talk to, or
    # (through its copy of the tuning scope) stop, the parent's workers.
    pool = pool_mod.CudnnPlanBuildPool(2, timeout_s=10.0, worker_cmd=fake_cmd("ok"))
    try:
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is not None
        procs = pool._all_processes()
        pid = os.fork()
        if pid == 0:
            ok = pool.build(SPEC, device_index=0, heur_modes=[0]) is None
            pool.disable("child")
            pool.shutdown()
            os._exit(0 if ok else 1)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        assert all(p.poll() is None for p in procs)
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is not None
    finally:
        pool.shutdown()


def _wait_child(pid, timeout_s):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return os.waitstatus_to_exitcode(status)
        time.sleep(0.05)
    os.kill(pid, 9)
    os.waitpid(pid, 0)
    return None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_child_forked_during_a_build_exits_without_hanging(fake_cmd):
    # Forked while another thread holds the pool lock: the child's copy of the
    # lock stays held, so its inherited scope exit must not wait for it.
    pool = pool_mod.CudnnPlanBuildPool(2, timeout_s=10.0, worker_cmd=fake_cmd("ok"))
    try:
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is not None
        with pool._lock:
            pid = os.fork()
            if pid == 0:
                pool.disable("child")
                pool.shutdown()
                os._exit(0)
        assert _wait_child(pid, 5) == 0
    finally:
        pool.shutdown()


def test_failed_spawn_stops_the_workers_already_started(fake_cmd, monkeypatch):
    started = []
    real_popen = pool_mod.subprocess.Popen

    def popen(*args, **kwargs):
        if started:
            raise OSError("cannot start worker")
        proc = real_popen(*args, **kwargs)
        started.append(proc)
        return proc

    monkeypatch.setattr(pool_mod.subprocess, "Popen", popen)
    pool = _pool(fake_cmd, "ok")
    try:
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is None
        assert started and all(p.poll() is not None for p in started)
        assert not pool._stderr_logs
    finally:
        pool.shutdown()


def test_plans_built_but_not_exported_are_returned_to_build_here(fake_cmd):
    pool = _pool(fake_cmd, "inproc")
    try:
        candidates, built, build_here = pool.build(SPEC, device_index=0, heur_modes=[0])
        assert not pool.broken
    finally:
        pool.shutdown()
    assert candidates == CANDIDATES
    assert [tactic for tactic, _ in built] == CANDIDATES[1:]
    assert build_here == [CANDIDATES[0]]


def test_pool_is_none_outside_a_tuning_scope(monkeypatch):
    monkeypatch.setenv(pool_mod.ENV_VAR, "2")
    assert pool_mod.get_cudnn_plan_build_pool() is None


def test_scope_exit_stops_workers(fake_cmd, monkeypatch):
    with tuning_resources_scope():
        pool = _scoped_pool(monkeypatch, fake_cmd, "ok")
        assert pool_mod.get_cudnn_plan_build_pool() is pool
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is not None
        procs = pool._all_processes()
        assert procs and all(p.poll() is None for p in procs)
    assert all(p.poll() is not None for p in procs)
    assert pool_mod.get_cudnn_plan_build_pool() is None


def test_nested_scope_shares_one_pool(fake_cmd, monkeypatch):
    with tuning_resources_scope():
        pool = _scoped_pool(monkeypatch, fake_cmd, "ok")
        with tuning_resources_scope():
            assert pool_mod.get_cudnn_plan_build_pool() is pool
            assert pool.build(SPEC, device_index=0, heur_modes=[0]) is not None
            procs = pool._all_processes()
        assert all(p.poll() is None for p in procs)
    assert all(p.poll() is not None for p in procs)


def test_scope_exit_on_error_stops_workers(fake_cmd, monkeypatch):
    procs = []
    with pytest.raises(RuntimeError), tuning_resources_scope():
        pool = _scoped_pool(monkeypatch, fake_cmd, "ok")
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is not None
        procs = pool._all_processes()
        raise RuntimeError("tuning failed")
    assert procs and all(p.poll() is not None for p in procs)


def test_failure_keeps_pool_off_in_next_scope(fake_cmd, monkeypatch, caplog):
    with tuning_resources_scope():
        pool = _scoped_pool(monkeypatch, fake_cmd, "exit")
        assert pool.build(SPEC, device_index=0, heur_modes=[0]) is None
    caplog.clear()
    with caplog.at_level("WARNING"), tuning_resources_scope():
        assert pool_mod.get_cudnn_plan_build_pool() is None
    assert not caplog.text


def test_bad_env_value_warns_once(monkeypatch, caplog):
    monkeypatch.setenv(pool_mod.ENV_VAR, "two")
    with caplog.at_level("WARNING"), tuning_resources_scope():
        assert pool_mod.get_cudnn_plan_build_pool() is None
        assert pool_mod.get_cudnn_plan_build_pool() is None
    assert caplog.text.count(pool_mod.ENV_VAR) == 1


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_live_forked_child_does_not_block_scope_exit(fake_cmd, monkeypatch):
    # A child forked during tuning inherits the workers' stdin pipes. Unless it
    # drops them, the workers never see EOF when the scope exits, and the stop
    # deadline kills them (return code -9) instead of letting them exit.
    release_r, release_w = os.pipe()
    pid = None
    try:
        with tuning_resources_scope():
            pool = _scoped_pool(monkeypatch, fake_cmd, "ok", workers="3")
            assert pool.build(SPEC, device_index=0, heur_modes=[0]) is not None
            procs = pool._all_processes()
            pid = os.fork()
            if pid == 0:
                os.close(release_w)
                os.read(release_r, 1)  # alive until the parent has shut down
                os._exit(0)
        assert [p.returncode for p in procs] == [0] * len(procs)
    finally:
        os.close(release_r)
        os.close(release_w)
        if pid:
            assert _wait_child(pid, 10) == 0


def test_live_pool_registry_does_not_keep_pools_alive(fake_cmd):
    import gc
    import weakref

    pool = _pool(fake_cmd, "ok")
    assert pool in pool_mod._live_pools
    ref = weakref.ref(pool)
    del pool
    gc.collect()
    assert ref() is None
