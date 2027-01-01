"""Disk cache and parallel precompilation of the BF16 CuTe-DSL GEMM kernels.

Covers the three ``mm_bf16(backend="cute-dsl")`` kernel families (direct, warp
split-K, cluster split-K): numerics through the disk-cache path, reuse across
processes, parallel precompilation, concurrent processes sharing one cache, the
cache-disabled and single-worker fallbacks, and CUDA graph capture of kernels
loaded from disk. Multi-process cases run scripts in subprocesses with their
own ``FLASHINFER_WORKSPACE_BASE``.
"""

import dataclasses
import json
import os
import subprocess
import sys
import textwrap
import time
from concurrent.futures import Future

import pytest
import torch
from filelock import FileLock, Timeout

pytest.importorskip("cutlass.cute")

from flashinfer.utils import get_compute_capability  # noqa: E402


def _is_sm10x() -> bool:
    return (
        torch.cuda.is_available()
        and get_compute_capability(torch.device("cuda"))[0] == 10
    )


pytestmark = pytest.mark.skipif(
    not _is_sm10x(), reason="BF16 CuTe-DSL GEMM kernels need SM100-family GPUs"
)

M, N, K = 4, 4096, 5120

# Runs the three families (with and without bias where supported), checks the
# results and prints the kernels compiled in this process as JSON.
_SCRIPT_PRELUDE = textwrap.dedent(
    """
    import json, os, sys, torch
    from flashinfer.jit import cute_dsl_core
    builds = []
    _build = cute_dsl_core.JitSpecCuteDsl.build
    def build(self):
        builds.append(self.name)
        _build(self)
    cute_dsl_core.JitSpecCuteDsl.build = build
    from flashinfer.gemm.kernels import dense_bf16_gemm_direct as d
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s
    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as w
    M, N, K = {m}, {n}, {k}
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = (torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.05).t()
    bias = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    CALLS = {{
        "direct": lambda out: d.run_direct_dense(a, b, out, True, d.default_tactic(M, N, K)),
        "warp": lambda out: w.run_warp_splitk_dense(a, b, out, True, w.default_tactic(M, N, K)),
        "warp_bias": lambda out: w.run_warp_splitk_dense(a, b, out, True, w.default_tactic(M, N, K), bias),
        "splitk": lambda out: s.run_splitk_dense(a, b, None, out, True, s.default_tactic(M, N, K)),
        "splitk_bias": lambda out: s.run_splitk_dense(a, b, bias, out, True, s.default_tactic(M, N, K)),
    }}
    def check(name, out):
        ref = a.float() @ b.float() + (bias.float() if name.endswith("bias") else 0)
        torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
    """
).format(m=M, n=N, k=K)

_RUN_ALL = _SCRIPT_PRELUDE + textwrap.dedent(
    """
    for name, call in CALLS.items():
        out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        call(out)
        torch.cuda.synchronize()
        check(name, out)
    print("RESULT " + json.dumps({"builds": builds}))
    """
)

# Autotunes mm_bf16(cute-dsl) on one shape: the runners precompile in workers.
_TUNE = textwrap.dedent(
    """
    import json, os, torch
    from flashinfer.jit import cute_dsl_core
    builds = []
    _build = cute_dsl_core.JitSpecCuteDsl.build
    def build(self):
        builds.append(self.name)
        _build(self)
    cute_dsl_core.JitSpecCuteDsl.build = build
    from flashinfer import mm_bf16
    from flashinfer.autotuner import autotune
    torch.manual_seed(0)
    w = torch.randn({n}, {k}, device="cuda", dtype=torch.bfloat16) * 0.05
    with autotune(tuning_buckets=(1, 2), round_up=True):
        mm_bf16(torch.randn(2, {k}, device="cuda", dtype=torch.bfloat16), w.t(),
                pdl=True, backend="cute-dsl")
    for m in (1, 2):
        a = torch.randn(m, {k}, device="cuda", dtype=torch.bfloat16)
        out = mm_bf16(a, w.t(), pdl=True, backend="cute-dsl")
        torch.testing.assert_close(out.float(), a.float() @ w.float().t(),
                                   rtol=2e-2, atol=2e-2)
    def parent(pid):
        try:
            with open(f"/proc/{{pid}}/stat") as f:
                return int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):  # exited meanwhile
            return None
    children = [p for p in os.listdir("/proc")
                if p.isdigit() and parent(p) == os.getpid()]
    print("RESULT " + json.dumps({{"builds": builds, "children": len(children)}}))
    """
).format(n=N, k=K)


def _require_two_workers(monkeypatch):
    """Skip when CPU or host-memory caps leave fewer than two workers."""
    from flashinfer.gemm import gemm_bf16_cute_dsl_precompile as pre

    monkeypatch.setenv("FLASHINFER_BF16_CUTE_DSL_COMPILE_WORKERS", "2")
    if pre._get_bf16_cute_dsl_compile_workers() < 2:
        pytest.skip("CPU or memory limits allow fewer than two compile workers")


def _env(workspace, **extra):
    env = dict(os.environ, FLASHINFER_WORKSPACE_BASE=str(workspace))
    env.pop("FLASHINFER_CUTE_DSL_DISABLE_CACHE", None)
    env.update(extra)
    return env


def _run(script, env):
    proc = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    line = [x for x in proc.stdout.splitlines() if x.startswith("RESULT ")][-1]
    return json.loads(line.removeprefix("RESULT "))


def _artifacts(workspace, module="bf16_gemm"):
    """Exported kernels of the BF16 modules (``<module>_<arch>_cute_dsl``)."""
    return sorted(p.name for p in workspace.rglob(f"{module}*_cute_dsl/*.o"))


def test_families_reuse_disk_cache_across_processes(tmp_path):
    """Correct results on a cold cache, then a second process compiles nothing."""
    env = _env(tmp_path)
    first = _run(_RUN_ALL, env)
    assert len(first["builds"]) == 5
    for module in ("bf16_gemm_direct", "bf16_gemm_warp_splitk", "bf16_gemm_splitk"):
        assert _artifacts(tmp_path, module), module
    second = _run(_RUN_ALL, env)
    assert second["builds"] == []


_ANY_N = _SCRIPT_PRELUDE + textwrap.dedent(
    """
    direct, warp = d.default_tactic(M, N, K), w.default_tactic(M, N, K)
    for n in (N, 1056, 256, 32):
        b = (torch.randn(n, K, device="cuda", dtype=torch.bfloat16) * 0.05).t()
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        for name, run in (
            ("direct", lambda out: d.run_direct_dense(a, b, out, True, direct)),
            ("warp_bias", lambda out: w.run_warp_splitk_dense(a, b, out, True, warp, bias)),
        ):
            out = torch.full((M, n), float("nan"), device="cuda", dtype=torch.bfloat16)
            run(out)
            torch.cuda.synchronize()
            check(name, out)
    print("RESULT " + json.dumps({"builds": builds}))
    """
)


def test_one_kernel_serves_every_n(tmp_path):
    """Direct and warp split-K take N at run time: one kernel per K and tactic."""
    result = _run(_ANY_N, _env(tmp_path))
    assert len(result["builds"]) == 2


def test_disabled_cache_compiles_in_process_without_artifacts(tmp_path):
    """FLASHINFER_CUTE_DSL_DISABLE_CACHE=1 keeps working and writes nothing."""
    env = _env(tmp_path, FLASHINFER_CUTE_DSL_DISABLE_CACHE="1")
    _run(_RUN_ALL, env)
    assert not any(tmp_path.rglob("*.o"))


def test_autotune_precompiles_in_workers(tmp_path, monkeypatch):
    """With workers the tuned kernels are compiled outside the tuning process."""
    _require_two_workers(monkeypatch)
    env = _env(tmp_path, FLASHINFER_BF16_CUTE_DSL_COMPILE_WORKERS="2")
    result = _run(_TUNE, env)
    artifacts = _artifacts(tmp_path)
    assert len(artifacts) > 4
    # The workers exit with the autotune context.
    assert result["children"] == 0
    # Single leftover kernels compile in the caller; the bulk comes from workers.
    assert len(result["builds"]) < len(artifacts) // 2
    assert _run(_TUNE, env)["builds"] == []


def test_single_worker_falls_back_to_sequential(tmp_path):
    """One worker means no subprocesses: every kernel compiles in the caller."""
    env = _env(tmp_path, FLASHINFER_BF16_CUTE_DSL_COMPILE_WORKERS="1")
    result = _run(_TUNE, env)
    assert len(result["builds"]) == len(_artifacts(tmp_path)) > 4


def test_concurrent_processes_share_one_cache(tmp_path, monkeypatch):
    """Processes tuning the same shapes at once all succeed on one cache."""
    _require_two_workers(monkeypatch)
    env = _env(tmp_path, FLASHINFER_BF16_CUTE_DSL_COMPILE_WORKERS="2")
    # Output goes to files: undrained pipes would block the processes (and
    # their workers) once the compile logs fill them.
    logs = [tmp_path / f"tune{i}.log" for i in range(3)]
    procs = []
    peak = 0
    deadline = time.monotonic() + 1200
    try:
        for log in logs:
            with open(log, "w") as out:
                procs.append(
                    subprocess.Popen(
                        [sys.executable, "-c", _TUNE],
                        env=env,
                        stdout=out,
                        stderr=subprocess.STDOUT,
                    )
                )
        tuners = {proc.pid for proc in procs}
        while any(proc.poll() is None for proc in procs):
            if time.monotonic() > deadline:
                pytest.fail(
                    "tuning processes did not finish:\n"
                    + "\n".join(log.read_text()[-2000:] for log in logs)
                )
            peak = max(peak, len(_live_workers(tuners)))
            time.sleep(0.05)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    for proc, log in zip(procs, logs, strict=True):
        assert proc.returncode == 0, log.read_text()
    # One set of workers for all processes on the cache, never more.
    assert 0 < peak <= 2
    # Every kernel was published once under its name, without temporaries.
    names = _artifacts(tmp_path)
    assert names and len(names) == len(set(names))
    assert not list(tmp_path.rglob("*.tmp.*"))
    assert _run(_TUNE, env)["builds"] == []


def test_kernels_loaded_from_disk_capture_in_cuda_graphs(tmp_path):
    """Disk-loaded kernels replay correctly in a CUDA graph with new inputs."""
    env = _env(tmp_path)
    _run(_RUN_ALL, env)
    script = _SCRIPT_PRELUDE + textwrap.dedent(
        """
        outs = {n: torch.empty(M, N, device="cuda", dtype=torch.bfloat16) for n in CALLS}
        for name, call in CALLS.items():
            call(outs[name])  # load before capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for name, call in CALLS.items():
                call(outs[name])
        a.normal_()
        graph.replay()
        torch.cuda.synchronize()
        for name in CALLS:
            check(name, outs[name])
        print("RESULT " + json.dumps({"builds": builds}))
        """
    )
    assert _run(script, env)["builds"] == []


def test_precompile_deduplicates_by_compile_key(tmp_path, monkeypatch):
    """Requests naming one kernel compile it once; cached ones are skipped."""
    from flashinfer.gemm import gemm_bf16_cute_dsl_precompile as pre
    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as w
    from flashinfer.jit import cute_dsl_core

    monkeypatch.setattr(cute_dsl_core.jit_env, "FLASHINFER_JIT_DIR", tmp_path)
    monkeypatch.setattr(cute_dsl_core, "get_tmpdir", lambda: tmp_path)
    # The effective count, not the request: CPU or memory caps may lower it.
    monkeypatch.setattr(pre, "_get_bf16_cute_dsl_compile_workers", lambda: 2)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    mapped = []

    class FakeWorkers:
        def __len__(self):
            return 2

        def pool(self):
            return self

        def submit(self, payloads, urgent=False):
            mapped.append([p["kernel_name"] for p in payloads])
            futures = [Future() for _ in payloads]
            for future, payload in zip(futures, payloads, strict=True):
                future.set_result((payload["kernel_name"], None))
            return futures

        def notify_builds(self):
            pass

    monkeypatch.setattr(
        "flashinfer.autotuner._resources.get_tuning_resource",
        lambda key, factory: FakeWorkers(),
    )
    tactics = w.autotune_tactics(M, N, K)[:3]
    requests = [
        (
            "warp_splitk",
            dict(
                dtype="torch.bfloat16",
                k=K,
                tactic=dataclasses.astuple(t),
                use_pdl=True,
                has_bias=False,
            ),
        )
        for t in tactics
    ]
    pre.precompile_bf16_cute_dsl_tactics(requests + requests, torch.device("cuda"))
    assert len(mapped) == 1 and len(mapped[0]) == len(set(mapped[0])) == 3


@pytest.mark.parametrize(
    "family, base, changes",
    [
        (
            "direct",
            dict(k=K, tactic=(128, 2, 4), use_pdl=True),
            [
                dict(k=K + 64),
                dict(tactic=(64, 2, 4)),
                dict(use_pdl=False),
            ],
        ),
        (
            "warp_splitk",
            dict(k=K, tactic=(32, 8, 256, 11, 2), use_pdl=True, has_bias=False),
            [
                dict(k=K + 256),
                dict(tactic=(32, 8, 256, 10, 2)),
                dict(use_pdl=False),
                dict(has_bias=True),
            ],
        ),
        (
            "splitk",
            dict(
                tactic=(64, 8, 2, 12),
                use_pdl=True,
                has_bias=False,
                leading_dims=(2, 1, 1),
                arch="sm_100",
            ),
            [
                dict(tactic=(64, 8, 2, 11)),
                dict(use_pdl=False),
                dict(has_bias=True),
                dict(leading_dims=(1, 1, 1)),
                dict(arch="sm_107"),
            ],
        ),
    ],
)
def test_disk_names_cover_compile_parameters(family, base, changes):
    """Every compile parameter changes the on-disk name; dtype is included."""
    from flashinfer.gemm import gemm_bf16_cute_dsl_precompile as pre

    def name(**overrides):
        params = dict(base, dtype="torch.bfloat16", **overrides)
        arch = params.pop("arch", None)
        module, args = pre._module_args(family, params)
        if arch is not None:
            args["arch"] = arch
        return module._disk_kernel_name(**args)

    names = [name()] + [name(**change) for change in changes]
    assert len(set(names)) == len(names)
    assert "bfloat16" in names[0]
    assert name() == names[0]


def _live_workers(parents):
    """PIDs of running BF16 CuTe-DSL compile workers started by ``parents``."""
    pids = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                if b"gemm_bf16_cute_dsl_precompile import _worker_main" not in f.read():
                    continue
            with open(f"/proc/{pid}/stat") as f:
                parent = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):  # exited meanwhile
            continue
        if parent in parents:
            pids.append(pid)
    return pids


_GPU_FREE_COMPILE = textwrap.dedent(
    """
    import os
    from pathlib import Path
    import torch
    from cutlass.cutlass_dsl.cutlass import CuTeDSL, CuteExperimentalDSL
    from flashinfer.gemm.kernels import dense_bf16_gemm_direct as d
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as s
    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as w
    dt = torch.bfloat16
    kernels = {
        "direct": d._make_compile_fn(dt, 5120, d.DirectTactic(128, 2, 4), True),
        "warp_splitk": w._make_compile_fn(dt, 5120, w.WarpSplitKTactic(32, 8, 256, 11, 2), True, True),
        "warp_splitk_fp32": w._make_compile_fn(
            dt, 5120, w.WarpSplitKTactic(32, 8, 256, 11, 2), True, False, torch.float32,
        ),
        "splitk": s._make_compile_fn(dt, s.SplitKTactic(64, 8, 2, 12), True, True, (2, 1, 1), "sm_100"),
    }
    for name, fn in kernels.items():
        out = Path(os.environ["FLASHINFER_WORKSPACE_BASE"]) / f"{name}.o"
        try:
            compiled = fn()
        except ValueError as error:
            assert os.environ["CUTE_EXPERIMENTAL_DSL_ARCH"] == "sm_100a", name
            assert "cache target sm_103a" in str(error), (name, error)
            continue
        assert os.environ["CUTE_EXPERIMENTAL_DSL_ARCH"] == "sm_103a", name
        assert compiled.capi_func is not None, name
        out.write_bytes(compiled.dump_to_object(name))
        for dsl in (CuTeDSL, CuteExperimentalDSL):
            assert dsl._get_dsl().envar.arch == "sm_103a", name
    assert not torch.cuda.is_initialized()
    print("RESULT {}")
    """
)


def test_compilation_needs_no_gpu(tmp_path):
    """Reject an incompatible target, then export for a matching one without a GPU."""
    env = _env(
        tmp_path,
        CUDA_VISIBLE_DEVICES="",
        CUTE_DSL_ARCH="sm_103a",
        CUTE_EXPERIMENTAL_DSL_ARCH="sm_100a",
        CUTE_EXPERIMENTAL_DSL_COMPILER_OPT="",
        _FLASHINFER_CUTE_DSL_WORKER_TARGET_ARCH="sm_103a",
        FLASHINFER_CUDA_ARCH_LIST="10.3a",
    )
    _run(_GPU_FREE_COMPILE, env)
    assert not list(tmp_path.glob("*.o"))
    env["CUTE_EXPERIMENTAL_DSL_ARCH"] = "sm_103a"
    _run(_GPU_FREE_COMPILE, env)
    for family in ("direct", "warp_splitk", "warp_splitk_fp32", "splitk"):
        assert _object_sms(tmp_path / f"{family}.o") == {103}


def test_workers_run_without_a_gpu():
    """Workers see no GPU but build for the caller's target and cache directory."""
    from cutlass.cutlass_dsl.cutlass import CuTeDSL, CuteExperimentalDSL

    from flashinfer.compilation_context import CompilationContext
    from flashinfer.gemm import gemm_bf16_cute_dsl_precompile as pre
    from flashinfer.jit.cute_dsl_core import _WORKER_TARGET_ARCH_ENV, _get_compile_arch

    env = pre._worker_env(torch.cuda.current_device())
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    # The kernels compile with the experimental DSL, which reads its own
    # variable; without it a GPU-less worker probes the driver at length.
    assert env[_WORKER_TARGET_ARCH_ENV].replace("_", "") == _get_compile_arch()
    assert env["CUTE_DSL_ARCH"] == CuTeDSL._get_dsl().envar.arch
    assert (
        env["CUTE_EXPERIMENTAL_DSL_ARCH"] == CuteExperimentalDSL._get_dsl().envar.arch
    )
    if "FLASHINFER_CUDA_ARCH_LIST" not in os.environ:
        archs = {tuple(a.split(".")) for a in env["FLASHINFER_CUDA_ARCH_LIST"].split()}
        assert archs == {
            (str(a), str(b)) for a, b in CompilationContext().TARGET_CUDA_ARCHS
        }


def test_busy_worker_slot_compiles_in_process(tmp_path):
    """While another process holds the workers, tuning compiles in process."""
    env = _env(tmp_path, FLASHINFER_BF16_CUTE_DSL_COMPILE_WORKERS="2")
    holder = textwrap.dedent(
        """
        import sys, time
        from filelock import FileLock
        from flashinfer.jit.core import get_tmpdir
        lock = FileLock(get_tmpdir() / "bf16_cute_dsl_compile_workers.lock")
        lock.acquire()
        print("held", flush=True)
        sys.stdin.read()
        """
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout.readline().strip() == "held"
        result = _run(_TUNE, env)
    finally:
        proc.communicate("")
    assert len(result["builds"]) == len(_artifacts(tmp_path)) > 4
    assert result["children"] == 0


def test_schedule_queues_what_profiling_requests(tmp_path, monkeypatch):
    """Before profiling, the kernels of every bucket and runner are queued
    once, bucket by bucket; per-bucket preparation asks for nothing else."""
    from flashinfer.autotuner import AutoTuner, autotune
    from flashinfer.gemm import gemm_base
    from flashinfer.gemm import gemm_bf16_cute_dsl_precompile as pre
    from flashinfer.jit import cute_dsl_core

    monkeypatch.setattr(cute_dsl_core.jit_env, "FLASHINFER_JIT_DIR", tmp_path)
    monkeypatch.setattr(cute_dsl_core, "get_tmpdir", lambda: tmp_path)
    monkeypatch.setattr(pre, "_get_bf16_cute_dsl_compile_workers", lambda: 2)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    submits = []

    class FakeWorkers:
        def __init__(self):
            self.scheduled = set()

        def __len__(self):
            return 2

        def pool(self):
            return self

        def submit(self, payloads, urgent=False):
            submits.append((urgent, [p["kernel_name"] for p in payloads]))
            futures = [Future() for _ in payloads]
            for future, payload in zip(futures, payloads, strict=True):
                future.set_result((payload["kernel_name"], None))
            return futures

    scope = FakeWorkers()  # one autotune context
    monkeypatch.setattr(
        "flashinfer.autotuner._resources.get_tuning_resource",
        lambda key, factory: scope,
    )
    a = torch.randn(2, K, device="cuda", dtype=torch.bfloat16)
    b = (torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.05).t()
    out = torch.empty(2, N, device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(1, device="cuda", dtype=torch.uint8)
    inputs = [a, b, None, True, out, workspace]
    runners = gemm_base._cute_dsl_bf16_runners(inputs)
    tuner = AutoTuner.get()
    with autotune(tuning_buckets=(1, 4, 16, 32), round_up=True):
        config = tuner._apply_tuning_overrides(gemm_base._BF16_GEMM_SM100_TUNING_CONFIG)
        profiles = tuner._generate_optimization_profiles(config, inputs)

        def keep(runner, tactics):
            return tactics

        runners[0].schedule_precompile(inputs, profiles, keep)
        for runner in runners[1:]:  # the other runners add nothing
            runner.schedule_precompile(inputs, profiles, keep)
        assert len(submits) == 1 and submits[0][0] is False
        scheduled = submits[0][1]
        assert len(scheduled) == len(set(scheduled))
        # What preparation asks for on the tensors the autotuner synthesizes.
        expected = []
        for profile in profiles:
            tensors = tuner._prepare_input_tensors(profile, inputs)
            for runner in runners:
                tactics = runner.get_valid_tactics(tensors, profile)
                if tactics:
                    expected += _disk_names(
                        runner._compile_requests(
                            tensors, [t for t in tactics if t != -1]
                        )
                    )
    assert scheduled == list(dict.fromkeys(expected))
    # A new autotune context schedules again.
    scope = FakeWorkers()
    with autotune(tuning_buckets=(1, 4, 16, 32), round_up=True):
        runners[0].schedule_precompile(inputs, profiles, keep)
    assert len(submits) == 2 and submits[1][1] == scheduled
    # Tactics the filter (the blocklist) drops are not queued.
    scope = FakeWorkers()
    with autotune(tuning_buckets=(1, 4, 16, 32), round_up=True):
        runners[0].schedule_precompile(inputs, profiles, lambda runner, tactics: [])
    assert len(submits) == 2


def _disk_names(requests):
    from flashinfer.gemm import gemm_bf16_cute_dsl_precompile as pre

    names = []
    for family, params in requests:
        module, args = pre._module_args(family, params)
        names.append(module._disk_kernel_name(**args))
    return names


def _object_sms(path):
    """SM versions of the CUDA ELF images embedded in an exported kernel."""
    import struct

    data = path.read_bytes()
    sms = set()
    start = data.find(b"\x7fELF", 1)
    while start > 0:
        if len(data) >= start + 52 and data[start + 4] == 2:
            (machine,) = struct.unpack_from("<H", data, start + 18)
            if machine == 190:  # EM_CUDA
                (flags,) = struct.unpack_from("<I", data, start + 48)
                abi_version = data[start + 8]
                sms.add((flags >> 8) & 0xFF if abi_version >= 8 else flags & 0xFF)
        start = data.find(b"\x7fELF", start + 1)
    return sms


def test_worker_kernels_target_the_device(tmp_path, monkeypatch):
    """Kernels built by the GPU-less workers carry this GPU's SM version."""
    _require_two_workers(monkeypatch)
    env = _env(tmp_path, FLASHINFER_BF16_CUTE_DSL_COMPILE_WORKERS="2")
    result = _run(_TUNE, env)
    objects = list(tmp_path.rglob("bf16_gemm*_cute_dsl/*.o"))
    assert len(result["builds"]) < len(objects) // 2  # mostly worker-built
    major, minor = torch.cuda.get_device_capability()
    sms = set().union(*(_object_sms(o) for o in objects))
    assert sms == {major * 10 + minor}


_BROKEN_WORKERS = {
    "exits at start": "import sys; sys.exit(3)",
    "fails to import": "import flashinfer_no_such_module",
    "hangs": "import sys, time; sys.stdin.buffer.read(1); time.sleep(600)",
}


@pytest.mark.parametrize(
    "entry", list(_BROKEN_WORKERS.values()), ids=list(_BROKEN_WORKERS)
)
def test_broken_workers_fail_their_kernels_and_exit(entry, monkeypatch):
    """Crashing, failing or hanging workers resolve every queued kernel with an
    error within the timeout, and close() leaves no process behind."""
    from flashinfer.gemm import gemm_bf16_cute_dsl_precompile as pre

    monkeypatch.setenv("FLASHINFER_BF16_CUTE_DSL_COMPILE_TIMEOUT", "3")
    monkeypatch.setattr(pre._CompileWorkers, "_ENTRY", entry)
    pool = pre._CompileWorkers(2, dict(os.environ))
    procs = [proc for proc, _ in pool._workers]
    payloads = [dict(module_name="m", kernel_name=f"k{i}") for i in range(5)]
    start = time.monotonic()
    try:
        results = [f.result(timeout=30) for f in pool.submit(payloads)]
        assert all(error for _, error in results)
        assert time.monotonic() - start < 20
        assert not pool.alive
    finally:
        pool.close()
    assert all(proc.poll() is not None for proc in procs)


_TUNE_BROKEN_WORKERS = (
    "from flashinfer.gemm import gemm_bf16_cute_dsl_precompile as pre\n"
    "pre._CompileWorkers._ENTRY = ("
    "'import os, pathlib, sys; "
    'pathlib.Path(os.environ["BROKEN_WORKER_MARKER"]).touch(); sys.exit(3)\')\n'
) + _TUNE


def test_autotune_compiles_in_process_when_workers_fail(tmp_path, monkeypatch):
    """Tuning still completes, with correct results, when every worker dies."""
    _require_two_workers(monkeypatch)
    marker = tmp_path / "worker_started"
    env = _env(
        tmp_path,
        FLASHINFER_BF16_CUTE_DSL_COMPILE_WORKERS="2",
        BROKEN_WORKER_MARKER=str(marker),
    )
    result = _run(_TUNE_BROKEN_WORKERS, env)
    assert marker.exists()  # workers were started (and died)
    assert len(result["builds"]) == len(_artifacts(tmp_path)) > 4
    assert result["children"] == 0


def test_busy_worker_slot_is_retried(tmp_path, monkeypatch):
    """A process that found the worker slot busy starts workers once it is free."""
    from flashinfer.gemm import gemm_bf16_cute_dsl_precompile as pre
    from flashinfer.jit import core

    monkeypatch.setattr(core, "get_tmpdir", lambda: tmp_path)
    started = []

    class FakeWorkers:
        alive = True

        def __init__(self, workers, env, busy_lock=None):
            started.append(workers)

        def close(self):
            pass

    monkeypatch.setattr(pre, "_CompileWorkers", FakeWorkers)
    monkeypatch.setattr(pre, "_worker_env", lambda device_index: {})
    holder = FileLock(tmp_path / "bf16_cute_dsl_compile_workers.lock")
    holder.acquire()
    try:
        with pre._worker_slot(2, 0) as slot:
            assert slot.pool() is None
            assert slot.pool() is None
            holder.release()
            assert isinstance(slot.pool(), FakeWorkers)
            assert slot.pool() is slot.pool()
            # The slot is held while the workers live.
            with pytest.raises(Timeout):
                FileLock(tmp_path / "bf16_cute_dsl_compile_workers.lock").acquire(
                    timeout=0
                )
        assert started == [2]
        FileLock(tmp_path / "bf16_cute_dsl_compile_workers.lock").acquire(timeout=0)
    finally:
        holder.release(force=True)
