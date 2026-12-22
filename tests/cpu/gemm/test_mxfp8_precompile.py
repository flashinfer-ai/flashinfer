"""MXFP8 precompilation preserves the kernel contract and shares cache work."""

import contextlib
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import io
import json
import os
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("cutlass")

from flashinfer.gemm import gemm_mm_mxfp8_precompile as precompile
from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _mm_mxfp8_cache_key
from flashinfer.gemm.kernels.utils import _rank_mm_mxfp8_autotune_tactics
from flashinfer.jit import JitBuildEvent, add_build_listener, core, cute_dsl_core

PERSISTENT = ((128, 128), (1, 1), False, False, 1)
SPLITK = ((128, 8), (1, 1), True, False, 2)


@pytest.mark.skipif(os.name != "posix", reason="process-group timeout cleanup")
def test_unguarded_caller_does_not_reexecute_while_holding_cache_lock(tmp_path):
    caller = tmp_path / "unguarded_caller.py"
    caller.write_text(
        textwrap.dedent(
            """
            from pathlib import Path
            import sys
            from filelock import FileLock

            print("probe: importing FlashInfer", flush=True)
            from flashinfer.gemm.gemm_mm_mxfp8_precompile import (
                _run_mm_mxfp8_precompile_pool,
            )

            root = Path(sys.argv[1])
            with (root / 'caller-executions').open('a') as stream:
                stream.write('entered\\n')
            # Deliberately no __main__ guard: this is an ordinary calling script.
            with FileLock(root / 'precompile.lock'):
                print("probe: starting compile workers", flush=True)
                # An invalid compile description exercises worker error fallback
                # without a GPU. Device -1 is a no-op in torch.cuda.set_device.
                _run_mm_mxfp8_precompile_pool(
                    [{'kernel_name': 'probe-0', 'device_index': -1},
                     {'kernel_name': 'probe-1', 'device_index': -1}], 2
                )
            """
        )
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(Path(p or os.getcwd())) for p in sys.path)
    process = subprocess.Popen(
        [sys.executable, str(caller), str(tmp_path)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        # The caller and two clean worker interpreters import Torch/FlashInfer.
        # A cold or contended CPU runner can spend over 40s on startup alone;
        # retain a finite deadlock guard without treating import latency as one.
        output, _ = process.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        pytest.fail(f"unguarded precompile caller timed out:\n{output}")
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    assert process.returncode == 0, output
    assert (tmp_path / "caller-executions").read_text() == "entered\n"
    assert output.count("precompile failed for probe-") == 2, output


@pytest.fixture
def cpu_cache(monkeypatch, tmp_path):
    from flashinfer.cute_dsl import utils

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_103a")
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.setattr(cute_dsl_core.jit_env, "FLASHINFER_JIT_DIR", tmp_path)
    monkeypatch.setattr(precompile, "_get_mm_mxfp8_compile_workers", lambda: 4)
    monkeypatch.setattr(
        precompile.torch.cuda, "device", lambda _: contextlib.nullcontext()
    )
    # Kernels take the occupancy at launch; preparation reads it only to pick
    # the scheduler, as the runner does. 148 SMs, one cluster per SM group.
    monkeypatch.setattr(utils, "get_max_active_clusters", lambda size: 148 // size)
    return tmp_path


def prepare(tactics, memory_cache=None, m=8):
    precompile.precompile_mm_mxfp8_tactics(
        tactics,
        m,
        512,
        4096,
        False,
        torch.bfloat16,
        {} if memory_cache is None else memory_cache,
        torch.device("cuda:0"),
    )


def test_concurrent_preparation_rechecks_disk_and_deduplicates(cpu_cache, monkeypatch):
    pools = []

    def fake_pool(payloads, workers):
        pools.append((payloads, workers))
        time.sleep(0.05)  # let the peer encounter the outstanding compile
        for payload in payloads:
            spec = cute_dsl_core.JitSpecCuteDsl(
                "mm_mxfp8", payload["kernel_name"], None, payload["source_sha256"]
            )
            spec.module_dir.mkdir(parents=True, exist_ok=True)
            spec.object_path.write_bytes(b"compiled")
            spec.meta_path.write_text(json.dumps(spec.expected_meta))

    monkeypatch.setattr(precompile, "_run_mm_mxfp8_precompile_pool", fake_pool)
    tactics = [PERSISTENT, PERSISTENT, SPLITK]
    with ThreadPoolExecutor(2) as executor:
        futures = [executor.submit(prepare, tactics) for _ in range(2)]
        for future in futures:
            future.result()
    assert len(pools) == 1
    payloads, workers = pools[0]
    assert len(payloads) == workers == 2
    split = next(p for p in payloads if p["cache_key"][-2] == 2)
    assert split["kernel_name"].endswith("_macdyn")
    assert "max_active_clusters" not in split
    prepare(tactics)
    assert len(pools) == 1


@pytest.mark.parametrize(
    "mode", ["disabled", "jit_disabled", "memory", "single", "one_worker"]
)
def test_no_unnecessary_compile_pool(cpu_cache, monkeypatch, mode):
    def unexpected(*args):
        pytest.fail("a compile pool should not be needed")

    monkeypatch.setattr(precompile, "_run_mm_mxfp8_precompile_pool", unexpected)
    cache = {}
    tactics = [PERSISTENT, SPLITK]
    if mode == "disabled":
        monkeypatch.setenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", "1")
    elif mode == "jit_disabled":
        monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    elif mode == "memory":
        for tile, cluster, swap, prefetch, slices in tactics:
            cache[
                (
                    0,
                    _mm_mxfp8_cache_key(
                        32,
                        tile,
                        cluster,
                        swap,
                        prefetch,
                        False,
                        torch.bfloat16,
                        slices,
                        False,
                    ),
                )
            ] = object()
    elif mode == "single":
        tactics = [PERSISTENT]
    else:
        monkeypatch.setattr(precompile, "_get_mm_mxfp8_compile_workers", lambda: 1)
    prepare(tactics, cache)


@pytest.mark.parametrize(
    "tactic,clc", [(PERSISTENT, False), (PERSISTENT, True), (SPLITK, False)]
)
def test_worker_builds_fp8_persistent_and_splitk_contract(monkeypatch, tactic, clc):
    import cutlass
    from flashinfer.gemm.kernels import dense_blockscaled_gemm_sm100 as persistent
    from flashinfer.gemm.kernels import dense_blockscaled_gemm_sm100_splitk as splitk

    created = []
    compiled = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda _: None)
    monkeypatch.setattr(
        persistent,
        "Sm100BlockScaledPersistentDenseGemmKernel",
        lambda *a, **kw: created.append(("persistent", a, kw)),
    )
    monkeypatch.setattr(
        splitk,
        "Sm100BlockScaledSplitKGemmKernel",
        lambda *a: created.append(("splitk", a)),
    )
    monkeypatch.setattr(
        precompile,
        "_make_blockscaled_gemm_compile_fn",
        lambda gemm, **kw: compiled.append(kw),
    )
    persist = Mock()
    monkeypatch.setattr(cute_dsl_core.JitSpecCuteDsl, "compile_and_persist", persist)
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_103a")
    tile, cluster, swap, prefetch, slices = tactic
    payload = dict(
        kernel_name="test",
        cache_key=_mm_mxfp8_cache_key(
            32, tile, cluster, swap, prefetch, True, torch.bfloat16, slices, clc
        ),
        device_index=0,
        source_sha256="test",
    )
    assert precompile._mm_mxfp8_precompile_worker(payload) == ("test", None)
    persist.assert_called_once_with(force=False)
    expected = (
        ("splitk", (32, tile, slices, True))
        if slices > 1
        else (
            "persistent",
            (32, tile, cluster, prefetch, True),
            {"use_clc_scheduler": clc},
        )
    )
    assert created == [expected]
    assert compiled[0]["ab_cutlass_dtype"] is cutlass.Float8E4M3FN
    assert compiled[0]["sf_dtype"] is cutlass.Float8E8M0FNU
    assert compiled[0]["ab_assumed_align"] == 16
    assert compiled[0]["swap_ab"] == swap
    assert compiled[0]["dynamic_max_active_clusters"] is True
    assert (compiled[0]["sf_m"], compiled[0]["sf_n"], compiled[0]["sf_k"]) == (1, 1, 1)


def test_preparation_compiles_clc_kernel_from_ten_waves(cpu_cache, monkeypatch):
    pools = []
    monkeypatch.setattr(
        precompile,
        "_run_mm_mxfp8_precompile_pool",
        lambda payloads, workers: pools.append(payloads),
    )
    # Four N tiles per M tile and 148 active clusters: 370 M tiles fill ten waves.
    # A smaller M in the same autotune bucket runs static, so both are compiled.
    prepare([PERSISTENT, SPLITK], m=369 * 128)
    prepare([PERSISTENT, SPLITK], m=370 * 128)
    assert [sorted(p["cache_key"][-2:] for p in payloads) for payloads in pools] == [
        [(1, False), (2, False)],
        [(1, False), (1, True), (2, False)],
    ]
    assert any("_clc1_" in p["kernel_name"] for p in pools[1])


def test_worker_budget_respects_cpu_and_cgroup(monkeypatch):
    monkeypatch.setenv("FLASHINFER_MM_MXFP8_CUTE_DSL_COMPILE_WORKERS", "8")
    # raising=False: Windows has no sched_getaffinity (the code under test
    # checks hasattr first).
    monkeypatch.setattr(
        precompile.os, "sched_getaffinity", lambda _: {0, 1, 2, 3}, raising=False
    )
    monkeypatch.setattr(precompile, "_available_host_memory_bytes", lambda: 2 << 30)
    assert precompile._get_mm_mxfp8_compile_workers() == 2
    monkeypatch.setattr(precompile, "_available_host_memory_bytes", lambda: 0)
    assert precompile._get_mm_mxfp8_compile_workers() == 0


@pytest.mark.parametrize("value,expected", [(None, 600), ("0", None), ("1.5", 1.5)])
def test_worker_chunk_timeout_configuration(monkeypatch, value, expected):
    name = "FLASHINFER_MM_MXFP8_CUTE_DSL_COMPILE_TIMEOUT"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert precompile._get_mm_mxfp8_compile_timeout() == expected


@pytest.mark.parametrize("value", ["-1", "nan", "inf"])
def test_worker_chunk_timeout_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("FLASHINFER_MM_MXFP8_CUTE_DSL_COMPILE_TIMEOUT", value)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        precompile._get_mm_mxfp8_compile_timeout()


def test_timed_out_workers_exit_and_release_cache_lock(cpu_cache, monkeypatch):
    children, locks = [], []
    run, popen, lock_type = subprocess.run, subprocess.Popen, precompile.FileLock

    def record_process(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    def stalled_worker(command, **kwargs):
        assert len(command) == 3  # no listener: the workers get no extra arguments
        # Keep the real process/timeout lifecycle, replacing only compiler work.
        return run([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)

    def record_lock(path, **kwargs):
        locks.append(path)
        return lock_type(path, **kwargs)

    monkeypatch.setattr(core, "_build_listeners", [])
    monkeypatch.setenv("FLASHINFER_MM_MXFP8_CUTE_DSL_COMPILE_TIMEOUT", "0.2")
    monkeypatch.setattr(precompile.subprocess, "Popen", record_process)
    monkeypatch.setattr(precompile.subprocess, "run", stalled_worker)
    monkeypatch.setattr(precompile, "FileLock", record_lock)
    with pytest.raises(subprocess.TimeoutExpired):
        prepare([PERSISTENT, SPLITK])
    assert len(children) == 2
    assert all(child.poll() is not None for child in children)
    assert len(locks) == 1
    with lock_type(locks[0], timeout=0):
        pass


def test_builds_written_before_the_timeout_reach_the_listeners(cpu_cache, monkeypatch):
    builds = [JitBuildEvent("build", "cute_dsl", name, 1.0, 2.0, 3) for name in "ab"]
    unwritten = iter(builds)
    run = subprocess.run

    def stalled_worker(command, **kwargs):
        # One build finished, then the timeout cut the next one's line short.
        build = next(unwritten)
        name, directory = command[3], command[4]
        with open(os.path.join(directory, f"{name}.{build.name}.jsonl"), "ab") as f:
            f.write(
                json.dumps(dataclasses.asdict(build)).encode() + b'\n\xff{"event": '
            )
        return run([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)

    monkeypatch.setattr(core, "_build_listeners", [])
    events = []
    add_build_listener(events.append)
    monkeypatch.setenv("FLASHINFER_MM_MXFP8_CUTE_DSL_COMPILE_TIMEOUT", "0.2")
    monkeypatch.setattr(precompile.subprocess, "run", stalled_worker)
    with pytest.raises(subprocess.TimeoutExpired):
        prepare([PERSISTENT, SPLITK])
    assert sorted(events, key=lambda event: event.name) == builds
    assert not list(core.get_tmpdir().glob("mm_mxfp8.builds.*"))


def test_unreadable_builds_are_reported(cpu_cache, monkeypatch, caplog):
    build = JitBuildEvent("build", "cute_dsl", "a", 1.0, 2.0, 3)

    def worker(command, **kwargs):
        # A folder in place of a builds file cannot be read, on any platform.
        os.makedirs(os.path.join(command[4], f"{command[3]}.0.jsonl"), exist_ok=True)
        with open(os.path.join(command[4], f"{command[3]}.4.jsonl"), "a") as f:
            f.write(json.dumps(dataclasses.asdict(build)) + "\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(core, "_build_listeners", [])
    events = []
    add_build_listener(events.append)
    monkeypatch.setattr(precompile.subprocess, "run", worker)
    prepare([PERSISTENT, SPLITK])
    assert events == [build, build]
    assert "cannot read build records" in caplog.text


@pytest.mark.skipif(os.name != "posix", reason="FIFOs in a directory")
def test_a_fifo_in_place_of_a_builds_file_is_not_read(cpu_cache, monkeypatch, caplog):
    build = JitBuildEvent("build", "cute_dsl", "a", 1.0, 2.0, 3)
    fifos = []

    def worker(command, **kwargs):
        # Reading a FIFO that nobody writes to would never end.
        fifo = os.path.join(command[4], f"{command[3]}.0.jsonl")
        with contextlib.suppress(FileExistsError):
            os.mkfifo(fifo)
        fifos.append(fifo)
        with open(os.path.join(command[4], f"{command[3]}.4.jsonl"), "a") as f:
            f.write(json.dumps(dataclasses.asdict(build)) + "\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(core, "_build_listeners", [])
    events = []
    add_build_listener(events.append)
    monkeypatch.setattr(precompile.subprocess, "run", worker)
    # A read of the FIFO fails the test after 30 s instead of hanging it.
    unblock = threading.Timer(30, lambda: os.close(os.open(fifos[0], os.O_RDWR)))
    unblock.daemon = True
    unblock.start()
    start = time.monotonic()
    try:
        prepare([PERSISTENT, SPLITK])
    finally:
        unblock.cancel()
        for fifo in fifos:
            with contextlib.suppress(OSError):
                os.unlink(fifo)
    assert time.monotonic() - start < 30
    assert events == [build, build]
    assert "cannot read build records" in caplog.text


def test_only_whole_build_records_are_read(cpu_cache, monkeypatch):
    whole, cut = [
        JitBuildEvent("build", "cute_dsl", name, 1.0, 2.0, 3) for name in "ab"
    ]

    def worker(command, **kwargs):
        with open(os.path.join(command[4], f"{command[3]}.4.jsonl"), "a") as f:
            # A whole line that is not a build record is skipped.
            f.write("not a build record\n")
            f.write(json.dumps(dataclasses.asdict(whole)) + "\n")
        # Cut just before its newline, a record is still valid JSON; its
        # worker has written it whole elsewhere.
        with open(os.path.join(command[4], f"{command[3]}.5.jsonl"), "w") as f:
            f.write(json.dumps(dataclasses.asdict(cut)))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(core, "_build_listeners", [])
    events = []
    add_build_listener(events.append)
    monkeypatch.setattr(precompile.subprocess, "run", worker)
    prepare([PERSISTENT, SPLITK])
    assert events == [whole, whole]


def test_a_killed_runs_builds_are_left_unread(cpu_cache, monkeypatch):
    old, new = [JitBuildEvent("build", "cute_dsl", name, 1.0, 2.0, 3) for name in "ab"]
    # Another run's token, a killed run's: its builds are not this run's.
    other = core.get_tmpdir() / "mm_mxfp8.builds.other.3.jsonl"
    other.write_text(json.dumps(dataclasses.asdict(old)) + "\n")

    def worker(command, **kwargs):
        with open(os.path.join(command[4], f"{command[3]}.4.jsonl"), "a") as f:
            f.write(json.dumps(dataclasses.asdict(new)) + "\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(core, "_build_listeners", [])
    events = []
    add_build_listener(events.append)
    monkeypatch.setattr(precompile.subprocess, "run", worker)
    prepare([PERSISTENT, SPLITK])
    assert events == [new, new]
    assert list(core.get_tmpdir().glob("mm_mxfp8.builds.*")) == [other]


def test_a_stale_module_directory_takes_no_builds(cpu_cache, monkeypatch):
    # Invalidating a stale module directory removes the files in it.
    stale = cute_dsl_core.JitSpecCuteDsl("mm_mxfp8", "precompile", None, "old")
    stale.module_dir.mkdir(parents=True)
    stale.meta_path.write_text(json.dumps(stale.expected_meta))
    offered = []

    def worker(command, **kwargs):
        offered.append(command[4:])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(core, "_build_listeners", [])
    add_build_listener(lambda build: None)
    monkeypatch.setattr(precompile.subprocess, "run", worker)
    prepare([PERSISTENT, SPLITK])
    assert offered[0] and str(stale.module_dir) not in offered[0]
    assert tempfile.gettempdir() not in offered[0]


@pytest.mark.parametrize("directories", [True, False])
def test_worker_writes_its_builds_for_the_parent_only(
    monkeypatch, tmp_path, directories
):
    heard = []  # a listener added at the worker's start (a sitecustomize)
    monkeypatch.setattr(core, "_build_listeners", [heard.append])
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)

    def compile_payload(payload):
        core._record_jit_build("cute_dsl", payload["kernel_name"], 1.0)
        return payload["kernel_name"], None

    monkeypatch.setattr(precompile, "_mm_mxfp8_precompile_worker", compile_payload)
    stdin = io.BytesIO(pickle.dumps([{"kernel_name": "k0"}]))
    monkeypatch.setattr(precompile.sys, "stdin", Mock(buffer=stdin))
    if directories:
        # The first directory that takes a file.
        precompile._mm_mxfp8_precompile_main(
            "builds", str(tmp_path / "absent"), str(tmp_path)
        )
        builds = tmp_path / f"builds.{os.getpid()}.jsonl"  # one file per worker
        records = [json.loads(line) for line in builds.read_text().splitlines()]
        assert ([record["name"] for record in records], heard) == (["k0"], [])
    else:  # the parent has no listener: the worker keeps its own
        precompile._mm_mxfp8_precompile_main()
        assert [build.name for build in heard] == ["k0"]


def test_a_cut_build_record_goes_whole_to_the_next_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "_build_listeners", [])
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)
    write, cut = os.write, []

    def short_write(fd, data):  # a full disk, say, cuts k0's record short
        if b'"k0"' in data and not cut:
            cut.append(data)
            return write(fd, data[:-1])  # all but the newline: still valid JSON
        return write(fd, data)

    def compile_payload(payload):
        core._record_jit_build("cute_dsl", payload["kernel_name"], 1.0)
        return payload["kernel_name"], None

    monkeypatch.setattr(precompile.os, "write", short_write)
    monkeypatch.setattr(precompile, "_mm_mxfp8_precompile_worker", compile_payload)
    stdin = io.BytesIO(pickle.dumps([{"kernel_name": "k0"}, {"kernel_name": "k1"}]))
    monkeypatch.setattr(precompile.sys, "stdin", Mock(buffer=stdin))
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    precompile._mm_mxfp8_precompile_main(
        "builds", str(tmp_path / "first"), str(tmp_path / "second")
    )
    builds = f"builds.{os.getpid()}.jsonl"
    # The cut line stays the last of its file, which the parent skips.
    assert (tmp_path / "first" / builds).read_bytes() == cut[0][:-1]
    records = (tmp_path / "second" / builds).read_text().splitlines()
    assert [json.loads(record)["name"] for record in records] == ["k0", "k1"]


def test_a_build_record_written_whole_is_not_resent_when_close_fails(
    monkeypatch, tmp_path, caplog
):
    monkeypatch.setattr(core, "_build_listeners", [])
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)
    write, close, fds, failed = os.write, os.close, [], []

    def record_write(fd, data):
        if b'"k0"' in data:
            fds.append(fd)
        return write(fd, data)

    def failing_close(fd):  # NFS, say, reports a deferred write error on close
        close(fd)
        if fd in fds and not failed:
            failed.append(fd)
            raise OSError("deferred write error")

    def compile_payload(payload):
        core._record_jit_build("cute_dsl", payload["kernel_name"], 1.0)
        return payload["kernel_name"], None

    monkeypatch.setattr(precompile.os, "write", record_write)
    monkeypatch.setattr(precompile.os, "close", failing_close)
    monkeypatch.setattr(precompile, "_mm_mxfp8_precompile_worker", compile_payload)
    stdin = io.BytesIO(pickle.dumps([{"kernel_name": "k0"}, {"kernel_name": "k1"}]))
    monkeypatch.setattr(precompile.sys, "stdin", Mock(buffer=stdin))
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    precompile._mm_mxfp8_precompile_main(
        "builds", str(tmp_path / "first"), str(tmp_path / "second")
    )
    builds = f"builds.{os.getpid()}.jsonl"
    records = (tmp_path / "first" / builds).read_text().splitlines()
    assert failed and [json.loads(record)["name"] for record in records] == ["k0", "k1"]
    assert not (tmp_path / "second" / builds).exists()
    assert "cannot close build records" in caplog.text


def test_worker_warns_when_no_directory_takes_its_builds(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(core, "_build_listeners", [])
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)

    def compile_payload(payload):
        core._record_jit_build("cute_dsl", payload["kernel_name"], 1.0)
        return payload["kernel_name"], None

    monkeypatch.setattr(precompile, "_mm_mxfp8_precompile_worker", compile_payload)
    stdin = io.BytesIO(pickle.dumps([{"kernel_name": "k0"}]))
    monkeypatch.setattr(precompile.sys, "stdin", Mock(buffer=stdin))
    precompile._mm_mxfp8_precompile_main("builds", str(tmp_path / "absent"))
    assert "no directory takes the build record of k0" in caplog.text


@pytest.mark.parametrize("sm_minor,low_m_only", [(0, False), (3, False), (7, True)])
def test_runner_precompiles_only_tactics_selected_by_tuner(
    monkeypatch, sm_minor, low_m_only
):
    from flashinfer.gemm import gemm_base

    calls = []
    monkeypatch.setattr(
        gemm_base, "precompile_mm_mxfp8_tactics", lambda *args: calls.append(args)
    )
    runner = gemm_base._cute_dsl_gemm_mxfp8_runner(
        10, sm_minor, False, torch.bfloat16, low_m_only=low_m_only
    )
    a, b = torch.empty(8, 4096), torch.empty(4096, 512)
    assert runner.precompile_tactics([a, b], [-1, SPLITK], None)
    assert calls[0][0] == [SPLITK]
    assert calls[0][1:4] == (8, 512, 4096)


def test_top_n_preserves_splitk_and_full_search_order():
    candidates = [((128, n), (1, 1), False, False, 1) for n in (64, 128, 192, 256)] + [
        SPLITK
    ]
    assert (
        _rank_mm_mxfp8_autotune_tactics(candidates, 8, 512, 4096, 148, 0) is candidates
    )
    bounded = _rank_mm_mxfp8_autotune_tactics(candidates, 8, 512, 4096, 148, 3)
    assert len(bounded) == 3
    assert SPLITK in bounded
    assert set(bounded) <= set(candidates)
    with pytest.raises(ValueError, match="budget"):
        _rank_mm_mxfp8_autotune_tactics(candidates, 8, 512, 4096, 148, 1)


def _sm100_candidate_pool(m, k):
    """Every (tile, cluster, swap_ab, prefetch) the SM100 enumeration can offer,
    plus the two low-M split-K tactics, without the kernel feasibility check."""
    from flashinfer.gemm.kernels.utils import (
        _CLUSTER_SHAPE_MN_CANDIDATES,
        _SM100_MMA_TILER_MN_CANDIDATES,
    )

    pool = [
        (tile, cluster, swap_ab, prefetch, 1)
        for tile in _SM100_MMA_TILER_MN_CANDIDATES
        for cluster in _CLUSTER_SHAPE_MN_CANDIDATES
        if tile[0] != 256 or cluster[0] >= 2
        for swap_ab in (False, True)
        for prefetch in ((False, True) if k >= 8192 else (False,))
    ]
    if m <= 32:
        pool += [((128, 8), (1, 1), True, False, s) for s in (2, 4)]
    return pool


@pytest.mark.parametrize("m", [1, 16, 32, 64, 512, 1792, 4096, 16384])
@pytest.mark.parametrize(
    "n,k", [(1792, 5120), (5120, 576), (28672, 4096), (1280, 8192)]
)
def test_default_shortlist_bounds_candidates(m, n, k):
    from flashinfer.gemm import gemm_base

    budget = gemm_base._MM_MXFP8_CUTE_DSL_DEFAULT_MAX_TACTICS
    pool = _sm100_candidate_pool(m, k)
    short = _rank_mm_mxfp8_autotune_tactics(pool, m, n, k, 148, budget)
    assert len(pool) >= 10 * budget
    assert len(short) == budget == len(set(short))
    assert set(short) <= set(pool)
    assert {t for t in pool if t[-1] > 1} <= set(short)
    assert short == _rank_mm_mxfp8_autotune_tactics(pool, m, n, k, 148, budget)
    if m <= 32:
        # Narrow swap-AB tiles, the narrowest covering M first.
        persistent = [t for t in short if t[-1] == 1]
        assert persistent[0][0] == (128, max(8, min(64, 1 << (m - 1).bit_length())))
        assert persistent[0][2]


@pytest.mark.parametrize("sm_minor,low_m_only", [(0, False), (3, False), (7, True)])
def test_runner_tactic_pool_signature_follows_budget(monkeypatch, sm_minor, low_m_only):
    from flashinfer.gemm import gemm_base

    runner = gemm_base._cute_dsl_gemm_mxfp8_runner(
        10, sm_minor, False, torch.bfloat16, low_m_only=low_m_only
    )
    name = "FLASHINFER_MM_MXFP8_CUTE_DSL_MAX_TACTICS"
    monkeypatch.delenv(name, raising=False)
    policy = gemm_base._MM_MXFP8_RANK_POLICY
    assert runner.get_tactic_cache_key([]) == (
        "max_tactics",
        gemm_base._MM_MXFP8_CUTE_DSL_DEFAULT_MAX_TACTICS,
        "rank",
        policy,
    )
    monkeypatch.setenv(name, "0")
    assert runner.get_tactic_cache_key([]) == ("max_tactics", 0)
    monkeypatch.setenv(name, "32")
    assert runner.get_tactic_cache_key([]) == ("max_tactics", 32, "rank", policy)
    monkeypatch.setenv(name, "-1")
    with pytest.raises(ValueError, match="nonnegative"):
        runner.get_tactic_cache_key([])


def test_budget_change_retunes_through_autotuner(monkeypatch):
    from flashinfer.autotuner import AutoTuner, TuningConfig, autotune
    from flashinfer.gemm import gemm_base

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
    persistent = [
        ((128, n), (1, 1), swap, False)
        for n in (64, 128, 192, 256)
        for swap in (False, True)
    ]
    monkeypatch.setattr(
        gemm_base, "_get_sm100_block_scaled_tactics", lambda **kwargs: persistent
    )
    monkeypatch.setattr(gemm_base, "get_device_sm_count", lambda device: 148)
    monkeypatch.setattr(gemm_base, "precompile_mm_mxfp8_tactics", lambda *args: None)
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)

    runner = gemm_base._cute_dsl_gemm_mxfp8_runner(10, 0, False, torch.bfloat16)
    # M above the split-K limit, so every candidate is a persistent tactic.
    m, n, k = 256, 512, 4096
    inputs = [
        torch.empty(m, k),
        torch.empty(k, n),
        torch.empty(1),
        torch.empty(1),
        torch.empty(1),
        torch.empty(m, n, dtype=torch.bfloat16),
        torch.empty(1),
    ]
    full = runner.get_valid_tactics(inputs, None)
    monkeypatch.setenv("FLASHINFER_MM_MXFP8_CUTE_DSL_MAX_TACTICS", "2")
    budgeted = runner.get_valid_tactics(inputs, None)
    assert len(budgeted) == 2 and set(budgeted) < set(full)
    # The fastest tactic is one the budget leaves out.
    fastest = next(t for t in full if t not in budgeted)
    calls = []

    def profile(self, runner, inputs, tactic, config, **kwargs):
        calls.append(tactic)
        return 1.0 if tactic == fastest else 5.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    config = TuningConfig()
    with autotune():
        assert tuner.choose_one("mxfp8_budget", [runner], config, inputs)[1] != fastest
    assert set(calls) == set(budgeted)

    # Returning to the full search must compare the tactics the budget dropped.
    monkeypatch.setenv("FLASHINFER_MM_MXFP8_CUTE_DSL_MAX_TACTICS", "0")
    calls.clear()
    with autotune():
        assert tuner.choose_one("mxfp8_budget", [runner], config, inputs)[1] == fastest
    assert set(calls) == set(full)

    # An unchanged budget reuses the winner without profiling.
    calls.clear()
    with autotune():
        assert tuner.choose_one("mxfp8_budget", [runner], config, inputs)[1] == fastest
    assert calls == []


@pytest.mark.parametrize("m", [1, 32, 64, 512, 1792, 4096, 16384])
@pytest.mark.parametrize(
    "n,k", [(1792, 5120), (5120, 576), (28672, 4096), (1280, 8192)]
)
def test_sm107_default_shortlist_bounds_candidates(m, n, k):
    import cutlass

    from flashinfer.gemm import gemm_base
    from flashinfer.gemm.kernels import utils

    budget = gemm_base._MM_MXFP8_SM107_DEFAULT_MAX_TACTICS
    pool = utils._get_sm107_mxfp8_tactics(m, n, k, cutlass.BFloat16)
    rank = utils._rank_sm107_mxfp8_autotune_tactics
    short = rank(pool, m, n, k, 148, budget)
    assert len(pool) >= 10 * budget
    assert 1 <= len(short) <= budget
    assert len(short) == len(set(short))
    assert set(short) <= set(pool)
    assert short == rank(pool, m, n, k, 148, budget)
    assert short[0] == utils._select_sm107_mm_mxfp8_cute_dsl_tactic(m, n, k, 148)
    assert rank(pool, m, n, k, 148, 0) == pool
    if m <= 32:
        # The split-K runners cover low M; only the untuned pick is profiled here.
        assert len(short) == 1


def test_sm107_runner_tactic_pool_signature_follows_budget(monkeypatch):
    from flashinfer.gemm import gemm_base

    runner = gemm_base._cute_dsl_gemm_mxfp8_sm107_runner(torch.bfloat16)
    name = "FLASHINFER_MM_MXFP8_CUTE_DSL_MAX_TACTICS"
    monkeypatch.delenv(name, raising=False)
    policy = gemm_base._SM107_MXFP8_RANK_POLICY
    assert runner.get_tactic_cache_key([]) == (
        "max_tactics",
        gemm_base._MM_MXFP8_SM107_DEFAULT_MAX_TACTICS,
        "rank",
        policy,
    )
    monkeypatch.setenv(name, "0")
    assert runner.get_tactic_cache_key([]) == ("max_tactics", 0)
