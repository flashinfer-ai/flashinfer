"""Unit tests for build_jit_specs() per-spec workdirs, locking, budgets, and overlays."""

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from filelock import FileLock, Timeout

from flashinfer.jit import core as jit_core
from flashinfer.jit import cpp_ext
from flashinfer.jit import env as jit_env
from flashinfer.jit.core import JitSpecNvcc, MissingJITCacheError, build_jit_specs
from flashinfer.jit.tinygemm2 import _PrebuiltOnlyJitSpec


def _spec(name: str, sources=()) -> JitSpecNvcc:
    return JitSpecNvcc(
        name=name,
        sources=[Path(s) for s in sources],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_dirs=None,
    )


@pytest.fixture
def isolated_jit(monkeypatch, tmp_path):
    jit_dir = tmp_path / "cache with space" / "cached_ops"
    monkeypatch.setattr(jit_env, "FLASHINFER_JIT_DIR", jit_dir)
    monkeypatch.setattr(
        jit_env, "get_aot_path", lambda name: tmp_path / "missing-aot" / name
    )
    monkeypatch.setattr(
        jit_core, "generate_ninja_build_for_op", lambda **kwargs: "dummy\n"
    )
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    return jit_dir


@pytest.mark.cpu_only
def test_build_jit_specs_uses_per_spec_workdir_lock_and_deduplicates(
    monkeypatch, isolated_jit
):
    specs = [_spec("first"), _spec("second"), _spec("first")]
    by_dir = {s.build_dir: s for s in specs}
    writes = []
    runs = []

    orig_write = JitSpecNvcc.write_ninja

    def counting_write(self):
        writes.append(self.name)
        return orig_write(self)

    def fake_run_ninja(workdir, ninja_file, verbose, max_jobs=None):
        spec = by_dir[Path(workdir)]
        assert Path(ninja_file) == spec.ninja_path
        lock = FileLock(spec.lock_path, thread_local=False)
        with pytest.raises(Timeout):
            lock.acquire(timeout=0)
        runs.append(spec.name)

    monkeypatch.setattr(JitSpecNvcc, "write_ninja", counting_write)
    monkeypatch.setattr(jit_core, "run_ninja", fake_run_ninja)
    build_jit_specs(specs)
    assert sorted(writes) == ["first", "second"]
    assert sorted(runs) == ["first", "second"]
    for spec in specs:
        lock = FileLock(spec.lock_path, thread_local=False)
        lock.acquire(timeout=0)
        lock.release()


@pytest.mark.cpu_only
def test_build_jit_specs_runs_specs_in_parallel(monkeypatch, isolated_jit):
    monkeypatch.setenv("FLASHINFER_JIT_PREBUILD_MAX_JOBS", "2")
    specs = [_spec("alpha"), _spec("beta")]
    barrier = threading.Barrier(2)

    def fake_run_ninja(workdir, ninja_file, verbose, max_jobs=None):
        barrier.wait(timeout=10)

    monkeypatch.setattr(jit_core, "run_ninja", fake_run_ninja)
    build_jit_specs(specs)


@pytest.mark.cpu_only
def test_build_jit_specs_source_aware_budget_and_ignores_zero(
    monkeypatch, isolated_jit
):
    monkeypatch.setenv("FLASHINFER_JIT_PREBUILD_MAX_JOBS", "0")
    monkeypatch.setenv("MAX_JOBS", "16")
    specs = [_spec(f"m{i}", sources=["a.cu", "b.cu"]) for i in range(9)]
    seen_jobs = []
    lock = threading.Lock()

    def fake_run_ninja(workdir, ninja_file, verbose, max_jobs=None):
        with lock:
            seen_jobs.append(max_jobs)

    monkeypatch.setattr(jit_core, "run_ninja", fake_run_ninja)
    build_jit_specs(specs)
    assert len(seen_jobs) == 9
    assert all(jobs == 2 for jobs in seen_jobs), seen_jobs


@pytest.mark.cpu_only
def test_build_jit_specs_disable_jit_refuses_before_write_ninja(
    monkeypatch, isolated_jit
):
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    spec = _spec("blocked")

    def boom(*args, **kwargs):
        raise AssertionError("must not write ninja or run ninja")

    monkeypatch.setattr(JitSpecNvcc, "write_ninja", boom)
    monkeypatch.setattr(jit_core, "run_ninja", boom)
    with pytest.raises(MissingJITCacheError):
        build_jit_specs([spec])


@pytest.mark.cpu_only
def test_build_jit_specs_prebuilt_only_refuses_before_write_ninja(
    monkeypatch, isolated_jit
):
    spec = _PrebuiltOnlyJitSpec(
        name="prebuilt_only",
        sources=[],
        extra_cflags=None,
        extra_cuda_cflags=None,
        extra_ldflags=None,
        extra_include_dirs=None,
        reason="cannot compile locally",
    )

    def boom(*args, **kwargs):
        raise AssertionError("must not write ninja or run ninja")

    monkeypatch.setattr(JitSpecNvcc, "write_ninja", boom)
    monkeypatch.setattr(jit_core, "run_ninja", boom)
    with pytest.raises(RuntimeError, match="cannot compile locally"):
        build_jit_specs([spec])


@pytest.mark.cpu_only
def test_build_jit_specs_cancels_queued_specs_on_failure(monkeypatch, isolated_jit):
    monkeypatch.setenv("FLASHINFER_JIT_PREBUILD_MAX_JOBS", "1")
    specs = [_spec(f"s{i}") for i in range(5)]
    ran = []

    def fake_run_ninja(workdir, ninja_file, verbose, max_jobs=None):
        name = Path(workdir).name
        ran.append(name)
        if name == "s0":
            raise RuntimeError("boom")

    monkeypatch.setattr(jit_core, "run_ninja", fake_run_ninja)
    with pytest.raises(RuntimeError, match="boom"):
        build_jit_specs(specs)
    assert ran == ["s0"]


@pytest.mark.cpu_only
def test_build_jit_specs_submit_failure_cleans_up_active_builds(
    monkeypatch, isolated_jit
):
    monkeypatch.setenv("FLASHINFER_JIT_PREBUILD_MAX_JOBS", "1")
    specs = [_spec("active"), _spec("queued"), _spec("submit_fails")]
    started = threading.Event()
    submit_failed = threading.Event()
    shutdown_entered = threading.Event()
    release = threading.Event()
    ran = []
    executors = []
    shutdown_calls = []

    def fake_run_ninja(workdir, ninja_file, verbose, max_jobs=None):
        name = Path(workdir).name
        ran.append(name)
        if name == "active":
            started.set()
            assert release.wait(timeout=10)

    class FailingOnThirdSubmitExecutor(ThreadPoolExecutor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._submit_count = 0
            self.pending_future = None
            executors.append(self)

        def submit(self, fn, /, *args, **kwargs):
            self._submit_count += 1
            if self._submit_count == 3:
                submit_failed.set()
                raise RuntimeError("cannot start thread")
            future = super().submit(fn, *args, **kwargs)
            if self._submit_count == 1:
                assert started.wait(timeout=10)
            else:
                self.pending_future = future
            return future

        def shutdown(self, wait=True, *, cancel_futures=False):
            shutdown_calls.append((wait, cancel_futures))
            shutdown_entered.set()
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(jit_core, "ThreadPoolExecutor", FailingOnThirdSubmitExecutor)
    monkeypatch.setattr(jit_core, "run_ninja", fake_run_ninja)

    result = {}

    def run_build():
        try:
            build_jit_specs(specs)
        except BaseException as exc:
            result["exc"] = exc

    lock = FileLock(isolated_jit / "tmp" / "flashinfer_jit.lock", thread_local=False)
    worker = threading.Thread(target=run_build)
    worker.start()
    try:
        assert started.wait(timeout=10)
        assert submit_failed.wait(timeout=10)
        assert shutdown_entered.wait(timeout=10)
        assert executors[0].pending_future is not None
        pending_cancelled = threading.Event()
        executors[0].pending_future.add_done_callback(
            lambda _future: pending_cancelled.set()
        )
        assert pending_cancelled.wait(timeout=10)

        with pytest.raises(Timeout):
            lock.acquire(timeout=0)
    finally:
        release.set()
        worker.join(timeout=10)

    assert not worker.is_alive()
    assert isinstance(result.get("exc"), RuntimeError)
    assert "cannot start thread" in str(result["exc"])
    assert ran == ["active"]
    assert executors[0].pending_future is not None
    assert executors[0].pending_future.cancelled()
    assert shutdown_calls[0] == (True, True)

    lock.acquire(timeout=0)
    lock.release()


@pytest.mark.cpu_only
def test_spdlog_overlay_skips_lock_when_already_populated(monkeypatch, tmp_path):
    src_dir = tmp_path / "src" / "spdlog" / "fmt" / "bundled"
    src_dir.mkdir(parents=True)
    (src_dir / "args.h").write_bytes(b"// args\n")
    (src_dir / "format.h").write_bytes(b"// plain\n")
    overlay_dir = tmp_path / "overlay"
    cpp_ext._get_spdlog_include_overlay.cache_clear()
    monkeypatch.setattr(cpp_ext, "patch_bundled_format_h", lambda text: text)
    cpp_ext._get_spdlog_include_overlay(src_dir, overlay_dir)

    cpp_ext._get_spdlog_include_overlay.cache_clear()

    def no_lock(*args, **kwargs):
        raise AssertionError("should not acquire write lock when up to date")

    monkeypatch.setattr(cpp_ext, "_overlay_init_lock", no_lock)
    cpp_ext._get_spdlog_include_overlay(src_dir, overlay_dir)
