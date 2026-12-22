"""The BF16 CuTe-DSL compile workers' busy lock across autotune contexts.

Runs real worker subprocesses with a stand-in entry point that answers each
payload without compiling, so no GPU or CuTe DSL is needed.
"""

import os
import threading

import pytest
from filelock import FileLock

from flashinfer import autotune
from flashinfer.gemm import gemm_bf16_cute_dsl_precompile as pre
from flashinfer.jit import add_build_listener, core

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


# The real worker loop, with a stand-in compile that records a build and, for
# the kernel "dies", exits before its reply.
_BUILDING_WORKER = (
    "import os, pickle, sys\n"
    "sys.path = pickle.load(sys.stdin.buffer)\n"
    "from flashinfer.gemm import gemm_bf16_cute_dsl_precompile as pre\n"
    "from flashinfer.jit import core\n"
    "def compile_payload(payload):\n"
    "    core._record_jit_build('cute_dsl', payload['kernel_name'], 1.0)\n"
    "    if payload['kernel_name'] == 'dies':\n"
    "        os._exit(1)\n"
    "    return payload['kernel_name'], None\n"
    "pre._bf16_cute_dsl_precompile_worker = compile_payload\n"
    "pre._worker_main()\n"
)


@pytest.fixture
def building_workers(echo_workers, monkeypatch):
    """The builds the listeners hear, with the thread that heard each."""
    monkeypatch.setattr(pre._CompileWorkers, "_ENTRY", _BUILDING_WORKER)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)
    monkeypatch.setattr(core, "_build_listeners", [])
    heard = []
    add_build_listener(
        lambda build: heard.append((build.name, threading.current_thread()))
    )
    return heard


def test_waited_builds_reach_the_callers_listeners(building_workers, monkeypatch):
    """The caller hears the builds of the kernels it waits for when the wait
    ends, even one a worker sent before it died without a reply."""
    monkeypatch.setattr(pre, "get_device_index", lambda device: 0)
    monkeypatch.setattr(pre, "_get_bf16_cute_dsl_compile_workers", lambda: 2)
    monkeypatch.setattr(pre, "_bf16_cute_dsl_payloads", lambda requests, _: requests)
    monkeypatch.setattr(pre, "_worker_env", lambda device_index: dict(os.environ))
    waited = _payloads("a") + [dict(module_name="m", kernel_name="dies")]
    with autotune(True):
        pre.precompile_bf16_cute_dsl_tactics(waited, "cuda:0")
        thread = threading.current_thread()
        assert sorted(building_workers) == [
            (name, thread) for name in ["a0", "a1", "a2", "dies"]
        ]
    assert len(building_workers) == 4  # not heard again on close


def test_other_builds_reach_the_listeners_when_the_workers_close(building_workers):
    """Builds nobody waited for (background compiles) are heard on close."""
    pool = pre._CompileWorkers(2, dict(os.environ))
    try:
        futures = pool.submit(_payloads("b"))
        # These workers import Torch and FlashInfer, which can take over 40s on
        # a cold CPU runner.
        assert [f.result(timeout=120) for f in futures] == [
            (f"b{i}", None) for i in range(3)
        ]
    finally:
        pool.close()
    thread = threading.current_thread()
    assert sorted(building_workers) == [(f"b{i}", thread) for i in range(3)]
