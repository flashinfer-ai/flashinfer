"""Check distributed declarations without importing CUDA test modules."""

import ast
import configparser
import fnmatch
import re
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
            and (
                launchers & names
                or any(
                    isinstance(node, ast.Constant) and node.value == "torchrun"
                    for node in ast.walk(tree)
                )
            )
            and not {"gpu_resources", "gpu_cases"} & names
        ):
            missing.append(str(path.relative_to(ROOT)))
    assert not missing, "GPU-launching files lack resource declarations:\n" + "\n".join(
        missing
    )


def test_device_guards_and_external_rank_cases_declare_resources():
    missing = []
    for path in (ROOT / "tests").rglob("test_*.py"):
        if {"cpu", "infra", "experimental", "test_helpers"} & set(
            path.relative_to(ROOT / "tests").parts
        ):
            continue
        source = path.read_text()
        tree = ast.parse(source)
        lines = source.splitlines()
        module_marks = [
            statement.value
            for statement in tree.body
            if isinstance(statement, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "pytestmark"
                for target in statement.targets
            )
        ]
        for function in tree.body:
            if not isinstance(
                function, ast.FunctionDef
            ) or not function.name.startswith("test_"):
                continue
            text = "\n".join(lines[function.lineno - 1 : function.end_lineno])
            decorators = " ".join(
                ast.unparse(value) for value in function.decorator_list
            )
            guarded_devices = re.search(r"device_count\(\)\s*<\s*2", text + decorators)
            secondary_device = any(
                isinstance(node, ast.Constant)
                and node.value == "cuda:1"
                or isinstance(node, ast.Call)
                and ast.unparse(node.func)
                in {"torch.cuda.device", "torch.cuda.set_device"}
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == 1
                for node in ast.walk(function)
            )
            external_ranks = any(
                isinstance(value, ast.Name) and value.id == "requires_dist"
                for value in function.decorator_list
            )
            self_launcher = re.search(r"device_count\(\)\s*<", text) and any(
                isinstance(node, ast.Call)
                and ast.unparse(node.func).split(".")[-1]
                in {
                    "spawn",
                    "start_processes",
                    "run_processes",
                    "multi_process_parallel",
                }
                for node in ast.walk(function)
            )
            if not (
                guarded_devices and secondary_device or external_ranks or self_launcher
            ):
                continue
            declarations = " ".join(
                [decorators, *(ast.unparse(value) for value in module_marks)]
            )
            if not any(
                value in declarations for value in ("gpu_resources", "gpu_cases")
            ):
                missing.append(f"{path.relative_to(ROOT)}::{function.name}")
    assert not missing, (
        "Multi-device/rank cases lack resource declarations:\n" + "\n".join(missing)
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
