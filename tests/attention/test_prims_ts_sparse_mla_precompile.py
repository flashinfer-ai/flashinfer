"""Parallel precompilation of the PrimTS sparse-MLA decode kernels.

``precompile_prims_ts_sparse_mla_decode`` plans a list of batch sizes without
compiling, keeps the distinct specializations missing from the disk cache and
compiles them in GPU-less workers. Each case runs in subprocesses with their
own ``FLASHINFER_WORKSPACE_BASE``.
"""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import pytest
import torch

pytest.importorskip("cutlass", minversion="4.7.0")

from flashinfer.utils import get_compute_capability  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)),
    reason="D576 sparse MLA precompile is tested on SM100/SM103",
)

HEADS, TOPK = 128, 2048
# Spans several split schedules; neighbouring sizes share a kernel.
BATCH_SIZES = (1, 2, 3, 5, 8, 10, 20)

_SCRIPT = textwrap.dedent(
    """
    import json, os, sys, torch
    from flashinfer.jit import cute_dsl_core
    builds = []
    _build = cute_dsl_core.JitSpecCuteDsl.build
    def build(self):
        builds.append(self.name)
        _build(self)
    cute_dsl_core.JitSpecCuteDsl.build = build
    from flashinfer.attention.prims_ts import (
        BatchSparseMLADecodePagedTSWrapper, precompile_prims_ts_sparse_mla_decode)
    kwargs = dict(max_topk={topk}, q_dtype=torch.float8_e4m3fn,
                  qk_rope_head_dim=64, kv_cache_format="native", return_lse=True)
    dev = torch.device("cuda")
    precompiled = precompile_prims_ts_sparse_mla_decode(dev, {heads}, {sizes}, **kwargs)
    precompile_builds = list(builds)
    builds.clear()
    if {check}:
        # The oracle module needs Triton; the parent test skips without it.
        sys.path.insert(0, {tests!r})
        from test_attention_ts_sparse_mla import _check_d576, _d576_inputs, _D576_SCALE
    for rows in {sizes}:
        w = BatchSparseMLADecodePagedTSWrapper()
        w.plan(dev, rows, {heads}, **kwargs)
        if {check}:
            q, kv, indices, lengths = _d576_inputs(rows, {heads}, {topk}, holes=0.2)
            out = torch.empty(rows, 1, {heads}, 512, device="cuda", dtype=torch.bfloat16)
            lse = torch.empty(rows, 1, {heads}, device="cuda")
            w.run(q, kv, indices, lengths, softmax_scale=_D576_SCALE, out=out, lse=lse,
                  validate=True)
            torch.cuda.synchronize()
            _check_d576(q, kv, indices, lengths, out, lse)
    print("RESULT " + json.dumps(dict(precompiled=precompiled,
          precompile_builds=precompile_builds, plan_builds=builds)))
    """
)


def _script(check=True):
    return _SCRIPT.format(
        heads=HEADS,
        topk=TOPK,
        sizes=BATCH_SIZES,
        check=check,
        tests=str(Path(__file__).parent),
    )


@pytest.fixture
def cache_workspace(tmp_path):
    if os.name != "nt":
        yield tmp_path
        return
    from flashinfer.jit import env as jit_env

    root = jit_env.FLASHINFER_CACHE_DIR
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="", dir=root, ignore_cleanup_errors=True
    ) as cache_dir:
        yield Path(cache_dir)


def _env(workspace, **extra):
    env = dict(os.environ, FLASHINFER_WORKSPACE_BASE=str(workspace))
    if os.name == "nt":
        env["FLASHINFER_CACHE_DIR"] = str(workspace)
    env.pop("FLASHINFER_CUTE_DSL_DISABLE_CACHE", None)
    env.update(extra)
    return env


def _run(script, env):
    proc = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    line = [x for x in proc.stdout.splitlines() if x.startswith("RESULT ")][-1]
    return json.loads(line.removeprefix("RESULT "))


def _artifacts(workspace):
    return sorted(p.name for p in workspace.rglob("prims_ts_mla_decode*_cute_dsl/*.o"))


def _require_two_workers():
    from flashinfer.gemm.gemm_bf16_cute_dsl_precompile import (
        cap_cute_dsl_compile_workers,
    )

    if cap_cute_dsl_compile_workers(2, worker_gib=2) < 2:
        pytest.skip("CPU or memory limits allow fewer than two compile workers")


def test_precompile_then_plan_loads_from_disk(cache_workspace):
    """Workers build every distinct kernel; planning then compiles nothing and
    the disk-loaded kernels match the FP64 oracle. A second process does no work."""
    pytest.importorskip("triton")  # the oracle module imports it
    _require_two_workers()
    env = _env(cache_workspace)
    first = _run(_script(), env)
    kernels = _artifacts(cache_workspace)
    assert 1 < len(kernels) < len(BATCH_SIZES)
    assert first["precompiled"] == len(kernels)
    # The caller never compiles: the workers published every kernel.
    assert first["precompile_builds"] == [] and first["plan_builds"] == []
    second = _run(_script(check=False), env)
    assert second == dict(precompiled=0, precompile_builds=[], plan_builds=[])


def test_concurrent_ranks_compile_each_kernel_once(tmp_path, cache_workspace):
    """Processes sharing one cache (TP ranks of a host) wait for one another
    and every kernel is published exactly once."""
    _require_two_workers()
    env = _env(cache_workspace)
    logs = [tmp_path / f"rank{i}.log" for i in range(3)]
    procs = []
    deadline = time.monotonic() + 1800
    try:
        for log in logs:
            with open(log, "w") as out:
                procs.append(
                    subprocess.Popen(
                        [sys.executable, "-c", _script(check=False)],
                        env=env,
                        stdout=out,
                        stderr=subprocess.STDOUT,
                    )
                )
        while any(proc.poll() is None for proc in procs):
            if time.monotonic() > deadline:
                pytest.fail("ranks did not finish")
            time.sleep(0.5)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    results = []
    for proc, log in zip(procs, logs, strict=True):
        text = log.read_text()
        assert proc.returncode == 0, text[-4000:]
        line = [x for x in text.splitlines() if x.startswith("RESULT ")][-1]
        results.append(json.loads(line.removeprefix("RESULT ")))
    kernels = _artifacts(cache_workspace)
    assert kernels and len(kernels) == len(set(kernels))
    assert not list(cache_workspace.rglob("*.tmp.*"))
    # One rank compiled everything; the others found it on disk.
    assert sorted(r["precompiled"] for r in results) == [0, 0, len(kernels)]
    assert all(r["precompile_builds"] == r["plan_builds"] == [] for r in results)


def test_disabled_cache_is_a_no_op(cache_workspace):
    """Without the disk cache there is nothing to share: plan() compiles."""
    env = _env(cache_workspace, FLASHINFER_CUTE_DSL_DISABLE_CACHE="1")
    script = _script(check=False).replace(str(BATCH_SIZES), "(1,)")
    result = _run(script, env)
    assert result["precompiled"] == 0
    assert not _artifacts(cache_workspace)
