"""The BF16 CuTe-DSL compile workers' busy lock across autotune contexts, and
the builds they report.

Runs real worker subprocesses with a stand-in entry point that answers each
payload without compiling, or a stand-in kernel, so no GPU or CuTe DSL is needed.
"""

import json
import os
import threading
import time

import pytest
from filelock import FileLock

from flashinfer import autotune
from flashinfer.gemm import gemm_bf16_cute_dsl_precompile as pre
from flashinfer.jit import add_build_listener, core, cute_dsl_core, env
from flashinfer.jit import remove_build_listener

_ECHO_WORKER = (
    "import os, pickle, sys\n"
    "pickle.load(sys.stdin.buffer)\n"
    f"out = os.fdopen(int(os.environ[{pre._WORKER_ENV!r}]), 'wb')\n"
    "while True:\n"
    "    try:\n"
    "        payload = pickle.load(sys.stdin.buffer)\n"
    "    except EOFError:\n"
    "        break\n"
    "    pickle.dump((payload['kernel_name'], None), out)\n"
    "    out.flush()\n"
)


@pytest.fixture
def echo_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "get_tmpdir", lambda: tmp_path)
    monkeypatch.setattr(pre._CompileWorkers, "_ENTRY", _ECHO_WORKER)


def _payloads(tag, n=3):
    return [dict(module_name="m", kernel_name=f"{tag}{i}") for i in range(n)]


def _compile_in_context(tag):
    """One autotune context: start workers, queue kernels, wait, close."""
    pool = pre._CompileWorkers(2, dict(os.environ), pre._BusyLock())
    try:
        futures = pool.submit(_payloads(tag), urgent=True)
        return [future.result(timeout=30) for future in futures]
    finally:
        pool.close()


def test_busy_lock_is_reacquired_by_the_next_context(echo_workers):
    """The driver thread that drains the queue releases the busy lock; the
    submitting thread must still be able to take it in a later context and
    to wait on the precompile lock (the hang of a fresh-cache autotune)."""
    assert _compile_in_context("a") == [(f"a{i}", None) for i in range(3)]
    assert _compile_in_context("b") == [(f"b{i}", None) for i in range(3)]
    with pre._precompile_lock():
        pass


def test_busy_lock_excludes_other_holders_while_work_is_queued(echo_workers, tmp_path):
    """Another process waiting on the precompile lock is held off while a
    kernel is queued or running, and gets the lock once the queue drains."""
    gate = threading.Event()
    real_finish = pre._CompileWorkers._finish

    def finish(self, items):
        gate.wait(30)
        real_finish(self, items)

    pool = pre._CompileWorkers(1, dict(os.environ), pre._BusyLock())
    try:
        pool._finish = finish.__get__(pool)
        futures = pool.submit(_payloads("c", 1))
        other = FileLock(pre._precompile_lock_path(), thread_local=False)
        with pytest.raises(TimeoutError):
            other.acquire(timeout=0.2)
        gate.set()
        futures[0].result(timeout=30)
        other.acquire(timeout=10)
        other.release()
    finally:
        gate.set()
        pool.close()


def test_failed_busy_lock_leaves_no_undriven_futures(echo_workers):
    """A submit whose busy-lock acquire raises registers no future, so the
    kernel is queued and driven on the next submit instead of waited on forever."""

    class FlakyLock(pre._BusyLock):
        fail = True

        def acquire(self):
            if FlakyLock.fail:
                FlakyLock.fail = False
                raise RuntimeError("busy lock unavailable")
            super().acquire()

    pool = pre._CompileWorkers(2, dict(os.environ), FlakyLock())
    try:
        with pytest.raises(RuntimeError, match="busy lock unavailable"):
            pool.submit(_payloads("d"), urgent=False)
        futures = pool.submit(_payloads("d"), urgent=True)
        assert [f.result(timeout=30) for f in futures] == [
            (f"d{i}", None) for i in range(3)
        ]
    finally:
        pool.close()


def test_busy_lock_retries_when_the_holder_unlinks_the_path(echo_workers):
    """A holder whose release unlinks the lock file (as some filelock versions
    do) must not leave the busy lock on the deleted inode: it would no longer
    exclude a process that opens the path afresh."""
    import fcntl

    path = pre._precompile_lock_path()
    holder = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    fcntl.flock(holder, fcntl.LOCK_EX)
    busy = pre._BusyLock()
    acquired = threading.Event()

    def take():
        busy.acquire()
        acquired.set()

    waiter = threading.Thread(target=take, daemon=True)
    waiter.start()
    try:
        assert not acquired.wait(0.5)
        os.unlink(path)
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)
        assert acquired.wait(10)
        other = FileLock(path, thread_local=False)
        with pytest.raises(TimeoutError):
            other.acquire(timeout=0.2)
    finally:
        busy.release()
    waiter.join(10)


_STAND_IN_KERNEL = """
import os
from pathlib import Path

from flashinfer.jit import core


class Kernel:
    def export_to_c(self, path, function_name):
        Path(path).touch()


def builder():
    return Kernel


def dying_builder():
    record = core._record_jit_build
    core._record_jit_build = lambda *build: (record(*build), os._exit(1))
    return Kernel
"""


def test_worker_builds_reach_the_callers_listeners(tmp_path, monkeypatch):
    """The thread that tunes reports the workers' builds, as logged: when the
    kernels it waits for are done, even if a worker died before its reply, and on
    leaving the context for the others."""
    (tmp_path / "stand_in_kernel.py").write_text(_STAND_IN_KERNEL)
    monkeypatch.syspath_prepend(tmp_path)
    log = tmp_path / "builds.jsonl"
    monkeypatch.setenv("FLASHINFER_JIT_BUILD_LOG", str(log))
    monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(tmp_path))
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_100a")
    cache = env.FLASHINFER_JIT_DIR.relative_to(env.FLASHINFER_CACHE_DIR)
    jit_dir = tmp_path / ".cache" / "flashinfer" / cache
    monkeypatch.setattr(env, "FLASHINFER_JIT_DIR", jit_dir)
    monkeypatch.setattr(pre, "get_device_index", lambda device: 0)
    monkeypatch.setattr(pre, "_worker_env", lambda device_index: dict(os.environ))
    monkeypatch.setattr(pre, "_get_bf16_cute_dsl_compile_workers", lambda: 2)
    monkeypatch.setattr(pre, "_bf16_cute_dsl_payloads", lambda names, _: names)

    def payloads(*names):
        specs = [cute_dsl_core.JitSpecCuteDsl("m", n, None, "test") for n in names]
        return specs, [
            dict(
                module_name="m",
                kernel_name=spec.kernel_name,
                module_dir=str(spec.module_dir),
                builder="stand_in_kernel:builder",
                builder_args=(),
                enable_tvm_ffi=True,
                source_sha256="test",
            )
            for spec in specs
        ]

    events, threads = [], set()

    def listener(event):
        events.append(event)
        threads.add(threading.current_thread())

    add_build_listener(listener)
    try:
        with autotune(True):
            _, waited = payloads("a0", "a1")
            waited[1]["builder"] = "stand_in_kernel:dying_builder"
            pre.precompile_bf16_cute_dsl_tactics(waited, "cuda:0")
            assert len(events) == 2
            specs, background = payloads("b0", "b1")
            pre.precompile_bf16_cute_dsl_tactics(background, "cuda:0", wait=False)
            deadline = time.monotonic() + 60
            while not all(spec.is_compiled for spec in specs):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert len(events) == 2
    finally:
        remove_build_listener(listener)
    records = map(json.loads, log.read_text().splitlines())
    assert sorted((e.name, e.pid, round(e.end_time, 3)) for e in events) == sorted(
        (r["name"], r["pid"], r["time"]) for r in records
    )
    assert len(events) == 4
    assert threads == {threading.current_thread()}
