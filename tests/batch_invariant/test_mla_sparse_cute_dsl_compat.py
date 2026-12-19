"""Device-free dual-API (CuTe DSL 4.8 and 4.9) compatibility tests for the frozen
batch-invariant sparse MLA kernel copy.

Upstream issue #10934: on ``nvidia-cutlass-dsl==4.9.0`` the tree-walking
``Task`` removes ``_run_task_body_impl`` / ``_run_task_body_persistent``, and the
frozen ``kernel/task_compat.py`` probed the removed attribute at import, so
``flashinfer.batch_invariant.mla`` failed to import (77 of 91
``test_mla_sparse.py`` cases failed at collection).

These tests run on CPU only:

- against the installed DSL (4.8 shape when ``Task._run_task_body_impl``
  exists, 4.9 shape when ``Task._run_selected_body`` exists);
- in a subprocess where the installed ``Task`` class is patched to the 4.9
  tree-walking shape (entry points deleted, ``_run_selected_body`` added), which
  reproduces the 4.9 import failure without installing 4.9 and verifies the fix;
- a ``pytest --collect-only`` of ``test_mla_sparse.py`` under the simulated 4.9
  shape, mirroring the issue's collection-time failures.
"""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("cutlass", reason="CuTe DSL not installed")

import flashinfer
from cutlass.experimental.task_scheduling.task import Task

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(flashinfer.__file__)))

_KERNEL_TASK_COMPAT = (
    "flashinfer.batch_invariant.mla.kernel.task_compat"
)
_KERNEL_TASKS = (
    "flashinfer.batch_invariant.mla.kernel.mla_decode.throughput_2cta.tasks"
)
_KERNEL_RESOURCES = (
    "flashinfer.batch_invariant.mla.kernel.mla_decode.throughput_2cta.resources"
)
_KERNEL = "flashinfer.batch_invariant.mla.kernel.mla_decode.throughput_2cta.kernel"

# Patch the installed Task class to the DSL 4.9 tree-walking shape before any
# flashinfer kernel module is imported: drop the pre-4.9 entry points and add the
# walker entry point, exactly what nvidia-cutlass-dsl==4.9.0 does.
_SIM_DSL49 = """
import cutlass.experimental.task_scheduling.task as _task_mod
_Task = _task_mod.Task
for _name in ("_run_task_body_impl", "_run_task_body_persistent"):
    if hasattr(_Task, _name):
        delattr(_Task, _name)
if not hasattr(_Task, "_run_selected_body"):
    def _run_selected_body(self, *args, **kwargs):
        raise NotImplementedError("simulated tree walker")
    _Task._run_selected_body = _run_selected_body
"""

_CHECK_49 = """
import json
import flashinfer.batch_invariant.mla  # the full chain the issue's failures hit
import flashinfer.batch_invariant.mla.kernel.task_compat as tc
import flashinfer.batch_invariant.mla.kernel.mla_decode.throughput_2cta.tasks as tasks
import flashinfer.batch_invariant.mla.kernel.mla_decode.throughput_2cta.resources as resources
import flashinfer.batch_invariant.mla.kernel.mla_decode.throughput_2cta.kernel as kernel
from cutlass.experimental.task_scheduling.task import Task
print(json.dumps({
    "tree_walking": tc.TS_TREE_WALKING_TASK,
    "accepts_context": tc._TASK_ACCEPTS_CONTEXT,
    "context_kwargs": tc.task_context_kwargs(None),
    "removed_impl": not hasattr(Task, "_run_task_body_impl"),
    "mixin_active": hasattr(tc.TaskCacheStageInfoMixin, "run_nodes"),
    "mla_task_bases": [b.__name__ for b in tasks.MlaTask.__mro__[:3]],
    "interleaved_49": hasattr(tasks.MlaInterleavedTask, "get_domain")
    and hasattr(tasks.MlaInterleavedTask, "end_work_tile"),
    "output_drain_49": hasattr(tasks.MlaOutputTmaTask, "_drain")
    and hasattr(tasks.MlaStagedOutputTask, "_drain"),
    "work_queue_impl": hasattr(
        resources.MlaWorkQueue, "_get_and_advance_work_tile_impl"
    ),
    "work_tile_region": hasattr(tasks, "work_tile_region"),
}))
"""


def _run_python(code: str, extra_pythonpath: str = ""):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in [_REPO_ROOT, extra_pythonpath, env.get("PYTHONPATH", "")] if p
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=_REPO_ROOT,
        timeout=600,
    )


def test_installed_dsl_probe_matches_task_api():
    """The import-time probe matches the installed DSL's Task API shape."""
    tc = __import__(_KERNEL_TASK_COMPAT, fromlist=["TS_TREE_WALKING_TASK"])
    assert hasattr(Task, "_run_selected_body") == tc.TS_TREE_WALKING_TASK
    # 4.8 and 4.9 both removed the explicit context argument; only 4.7 has it.
    expected_accepts_context = (
        not hasattr(Task, "_run_selected_body")
        and "context"
        in __import__("inspect").signature(Task._run_task_body_impl).parameters
    )
    assert expected_accepts_context == tc._TASK_ACCEPTS_CONTEXT
    assert tc.task_context_kwargs(None) == {}


def test_kernel_modules_import_on_installed_dsl():
    """The frozen kernel modules import and expose the compat surface."""
    tc = __import__(_KERNEL_TASK_COMPAT, fromlist=["x"])
    tasks = __import__(_KERNEL_TASKS, fromlist=["MlaTask"])
    resources = __import__(_KERNEL_RESOURCES, fromlist=["MlaWorkQueue"])
    __import__(_KERNEL, fromlist=["x"])
    assert issubclass(tasks.MlaTask, Task)
    assert issubclass(tasks.MlaTask, tc.TaskCacheStageInfoMixin)
    assert issubclass(tasks.MlaClcTask, Task)
    assert issubclass(tasks.MlaInterleavedTask, tasks.MlaTask)
    assert hasattr(tasks, "work_tile_region")
    assert hasattr(resources.MlaWorkQueue, "_get_and_advance_work_tile_impl")
    assert hasattr(resources.MlaWorkQueue, "next_static_work_tile")


@pytest.mark.skipif(
    not hasattr(Task, "_run_task_body_impl"),
    reason="installed DSL is already tree-walking (4.9+); 4.8 shape covered by "
    "test_installed_dsl_probe_matches_task_api",
)
def test_dsl48_legacy_entry_points_kept():
    """On the 4.8 shape the legacy overrides stay in place and are used."""
    tc = __import__(_KERNEL_TASK_COMPAT, fromlist=["x"])
    tasks = __import__(_KERNEL_TASKS, fromlist=["MlaTask"])
    assert tc.TS_TREE_WALKING_TASK is False
    # no-op mixin on 4.8: no walker hooks are added
    assert not hasattr(tc.TaskCacheStageInfoMixin, "run_nodes")
    assert hasattr(tasks.MlaTask, "_run_task_body_persistent")
    assert hasattr(tasks.MlaTask, "_run_one_mla_work_tile")
    assert hasattr(tasks.MlaInterleavedTask, "_run_one_mla_work_tile")
    # the 4.9-only branches must not be defined on the 4.8 shape
    assert "end_work_tile" not in tasks.MlaInterleavedTask.__dict__
    assert "get_domain" not in tasks.MlaInterleavedTask.__dict__
    assert "_drain" not in tasks.MlaOutputTmaTask.__dict__
    assert "_drain" not in tasks.MlaStagedOutputTask.__dict__


def test_simulated_dsl49_tree_walking_import():
    """Under the 4.9 tree-walking Task shape the frozen copy imports and probes cleanly."""
    proc = _run_python(_SIM_DSL49 + _CHECK_49)
    assert proc.returncode == 0, proc.stderr[-4000:]
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    assert info["removed_impl"] is True
    assert info["tree_walking"] is True
    assert info["accepts_context"] is False
    assert info["context_kwargs"] == {}
    assert info["mixin_active"] is True
    assert info["mla_task_bases"][:2] == ["MlaTask", "TaskCacheStageInfoMixin"]
    assert info["interleaved_49"] is True
    assert info["output_drain_49"] is True
    assert info["work_queue_impl"] is True
    assert info["work_tile_region"] is True


def test_simulated_dsl49_mla_sparse_collects():
    """tests/batch_invariant/test_mla_sparse.py collects under the 4.9 shape.

    Reproduces the collection-time import failure of issue #10934 (79 failed /
    9 passed / 3 skipped on SM100 with nvidia-cutlass-dsl 4.9.0) without a GPU.
    """
    test_file = os.path.join(_REPO_ROOT, "tests", "batch_invariant", "test_mla_sparse.py")
    assert os.path.isfile(test_file)
    code = _SIM_DSL49 + (
        "import runpy, sys\n"
        "sys.argv = ['pytest', '--collect-only', '-q', %r]\n"
        "import pytest\n"
        "raise SystemExit(pytest.main(sys.argv[1:]))\n" % test_file
    )
    proc = _run_python(code)
    assert proc.returncode == 0, proc.stderr[-4000:] + proc.stdout[-2000:]
    assert "error" not in proc.stdout.lower().splitlines()[-1]


def test_kernel_copy_remains_self_contained():
    """The port must not import the attention prims_ts tree (frozen-copy rule)."""
    import ast

    root = os.path.join(
        os.path.dirname(os.path.abspath(flashinfer.__file__)),
        "batch_invariant",
        "mla",
    )
    for base, _, names in os.walk(root):
        for name in names:
            if not name.endswith(".py"):
                continue
            path = os.path.join(base, name)
            with open(path) as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                modules = []
                if isinstance(node, ast.ImportFrom):
                    modules.append(node.module or "")
                elif isinstance(node, ast.Import):
                    modules += [a.name for a in node.names]
                for module in modules:
                    assert "attention" not in module.split("."), (path, module)


def test_linear_idx_from_tile_inverts_forward_mapping():
    """``MlaWorkQueue.linear_idx_from_tile`` must invert ``_work_tile_from_linear_idx``."""
    from types import SimpleNamespace

    resources = __import__(_KERNEL_RESOURCES, fromlist=["MlaWorkQueue"])
    # Unwrap @cute.jit to verify the pure-Python arithmetic directly on CPU.
    fn = getattr(
        resources.MlaWorkQueue.linear_idx_from_tile,
        "__wrapped__",
        resources.MlaWorkQueue.linear_idx_from_tile,
    )
    cluster_m, s_dim, b_dim, split_kv = 2, 3, 5, 2
    stub = SimpleNamespace(
        tile_sched_params=SimpleNamespace(
            cluster_shape_mnk=(cluster_m, 1, 1),
            problem_shape_s=s_dim,
            problem_shape_b=b_dim,
            split_kv=split_kv,
        )
    )
    total = cluster_m * s_dim * b_dim * split_kv
    for linear_idx in range(total):
        cluster_batch, cluster_idx = divmod(linear_idx, cluster_m)
        s_batch, s_idx = divmod(cluster_batch, s_dim)
        b_batch, b_idx = divmod(s_batch, b_dim)
        _, split_kv_idx = divmod(b_batch, split_kv)
        assert fn(stub, (cluster_idx, s_idx, b_idx, split_kv_idx)) == linear_idx
