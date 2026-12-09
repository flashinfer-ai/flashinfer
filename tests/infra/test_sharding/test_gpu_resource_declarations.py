"""Check distributed declarations without importing CUDA test modules."""

import ast
import configparser
import fnmatch
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


def test_gpu_launching_files_declare_resources():
    missing = []
    config = configparser.ConfigParser()
    config.read(ROOT / "pytest.ini")
    ignored = config.get("pytest", "norecursedirs", fallback="").split()
    launchers = {
        "spawn",
        "Process",
        "run_processes",
        "launch_ranks",
        "multi_process_parallel",
        "_run_multi_rank",
    }
    for path in (ROOT / "tests").rglob("test_*.py"):
        # Host-only suites deliberately simulate GPU launches and declarations.
        if {"cpu", "infra"} & set(path.relative_to(ROOT / "tests").parts):
            continue
        if any(
            fnmatch.fnmatchcase(str(parent), pattern)
            or fnmatch.fnmatchcase(parent.name, pattern)
            for parent in path.relative_to(ROOT).parents
            for pattern in ignored
        ):
            continue
        tree = ast.parse(path.read_text())
        if not any(
            isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and node.name.startswith(("test_", "Test"))
            for node in tree.body
        ):
            continue
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        names = {ast.unparse(node.func).split(".")[-1] for node in calls}
        uses_cuda = any(
            ast.unparse(node.func).endswith(("cuda.device_count", "cuda.set_device"))
            for node in calls
        )
        if (
            uses_cuda
            and launchers & names
            and not {"gpu_resources", "gpu_cases"} & names
        ):
            missing.append(str(path.relative_to(ROOT)))
    assert not missing, "GPU-launching files lack resource declarations:\n" + "\n".join(
        missing
    )


@pytest.mark.parametrize(
    "filename", ["test_cake_dcp_alltoall.py", "test_cake_ulysses_a2a.py"]
)
def test_shared_ulysses_workers_accept_file_rendezvous(filename):
    tree = ast.parse((ROOT / "tests/comm" / filename).read_text())
    targets = {
        node.args[1].id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "multi_process_parallel"
    }
    uri = "file:///tmp/flashinfer-test-rendezvous"

    class ReachedProcessGroup(Exception):
        pass

    def init_process_group(*args, **kwargs):
        assert kwargs["init_method"] == uri
        raise ReachedProcessGroup

    for function in tree.body:
        if not isinstance(function, ast.FunctionDef) or function.name not in targets:
            continue
        namespace = {
            "torch": SimpleNamespace(
                cuda=SimpleNamespace(set_device=lambda rank: None),
                device=lambda *args: None,
            ),
            "dist": SimpleNamespace(init_process_group=init_process_group),
        }
        # Execute the real worker up to process-group creation, with no GPU or kernels.
        exec(
            compile(ast.Module(body=[function], type_ignores=[]), filename, "exec"),
            namespace,
        )
        with pytest.raises(ReachedProcessGroup):
            namespace[function.name](
                2, 0, uri, *([None] * (len(function.args.args) - 3))
            )
