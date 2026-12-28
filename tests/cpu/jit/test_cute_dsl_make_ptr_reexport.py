"""CPU checks for CuTe DSL pointer re-exports."""

import ast
import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
DIRECT_MODULES = (
    "flashinfer/cute_dsl/utils.py",
    "flashinfer/fused_moe/cute_dsl/common/kernel_utils.py",
    "flashinfer/fused_moe/cute_dsl/rubin/utils.py",
    "flashinfer/experimental/b12x/_lib/utils.py",
)
BLACKWELL_MODULE = "flashinfer/fused_moe/cute_dsl/blackwell/utils.py"
RUNTIME_MODULES = (
    "flashinfer.cute_dsl.utils",
    "flashinfer.fused_moe.cute_dsl.common.kernel_utils",
    "flashinfer.fused_moe.cute_dsl.blackwell.utils",
    "flashinfer.fused_moe.cute_dsl.rubin.utils",
    "b12x._lib.utils",
)

pytestmark = pytest.mark.cpu_only


def _module_ast(path):
    return ast.parse((ROOT / path).read_text(encoding="utf-8"), filename=path)


@pytest.mark.parametrize("path", DIRECT_MODULES)
def test_direct_make_ptr_reexport_structure(path):
    tree = _module_ast(path)
    assert not any(
        isinstance(node, ast.ClassDef) and node.name == "_Pointer" for node in tree.body
    )
    assert not any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "make_ptr"
        for node in tree.body
    )
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "cutlass.cute.runtime"
        and any(
            alias.name == "make_ptr" and alias.asname is None for alias in node.names
        )
        for node in tree.body
    )


def test_blackwell_make_ptr_reexport_structure():
    tree = _module_ast(BLACKWELL_MODULE)
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)]
    assert not any(
        isinstance(node, ast.alias)
        and (node.name == "_Pointer" or node.asname == "_Pointer")
        or isinstance(node, ast.Name)
        and node.id == "_Pointer"
        or isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_Pointer"
        for node in ast.walk(tree)
    )
    assert any(
        node.module == "common.kernel_utils"
        and any(
            alias.name == "make_ptr" and alias.asname is None for alias in node.names
        )
        for node in imports
    )


def test_runtime_make_ptr_identity_and_alignment(monkeypatch):
    runtime = pytest.importorskip("cutlass.cute.runtime")
    cutlass = importlib.import_module("cutlass")
    monkeypatch.syspath_prepend(str(ROOT / "flashinfer/experimental/b12x/_compat"))
    for module_name in RUNTIME_MODULES:
        assert importlib.import_module(module_name).make_ptr is runtime.make_ptr

    ptr = runtime.make_ptr(
        cutlass.Float32, 16, cutlass.AddressSpace.gmem, assumed_align=16
    )
    assert ptr is not None
    with pytest.raises(AssertionError, match="16 bytes aligned"):
        runtime.make_ptr(
            cutlass.Float32, 20, cutlass.AddressSpace.gmem, assumed_align=16
        )
