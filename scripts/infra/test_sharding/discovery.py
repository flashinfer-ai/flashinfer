"""Find declared GPU tests without importing CUDA modules or guessing launchers."""

from __future__ import annotations

import ast
from pathlib import Path


def discover(
    test_paths: tuple[Path, ...],
    *,
    node_count: int | None = None,
    excluded: tuple[Path, ...] = (),
) -> list[Path]:
    exclusions = {path.resolve() for path in excluded}
    found = set()
    for target in test_paths:
        if not target.exists():
            raise FileNotFoundError(f"test scope does not exist: {target}")
        files = [target] if target.is_file() else target.rglob("test_*.py")
        for path in files:
            resolved = path.resolve()
            if any(
                value == resolved or value in resolved.parents for value in exclusions
            ):
                continue
            tree = ast.parse(path.read_bytes(), filename=str(path))
            helper_declared = any(
                isinstance(node, ast.ImportFrom)
                and node.module == "tests.comm.test_helpers.distributed"
                and any(alias.name == "gpu_cases" for alias in node.names)
                for node in ast.walk(tree)
            )
            if (
                helper_declared
                or any(
                    isinstance(node, ast.Attribute)
                    and node.attr == "gpu_resources"
                    and isinstance(node.value, ast.Attribute)
                    and node.value.attr == "mark"
                    for node in ast.walk(tree)
                )
            ) and (node_count is None or _supports_nodes(tree, node_count)):
                found.add(path)
    return sorted(found)


def _supports_nodes(tree: ast.AST, node_count: int) -> bool:
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "gpu_resources"
        ):
            continue
        if any(kw.arg is None for kw in node.keywords):
            return True
        value = next((kw.value for kw in node.keywords if kw.arg == "nodes"), None)
        if value is None:
            if node_count == 1:
                return True
            continue
        try:
            if node_count in ast.literal_eval(value):
                return True
        except (ValueError, TypeError):
            return True  # Dynamic declarations need authoritative collection.
    return node_count == 1 and any(
        isinstance(node, ast.ImportFrom)
        and node.module == "tests.comm.test_helpers.distributed"
        and any(alias.name == "gpu_cases" for alias in node.names)
        for node in ast.walk(tree)
    )


def declared_architecture(path: Path) -> int | None:
    values = set()
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "gpu_resources"
        ):
            for keyword in node.keywords:
                if (
                    keyword.arg == "architecture"
                    and isinstance(keyword.value, ast.Constant)
                    and type(keyword.value.value) is int
                ):
                    values.add(keyword.value.value)
    return next(iter(values)) if len(values) == 1 else None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int)
    parser.add_argument("--exclude-test-path", type=Path, action="append", default=[])
    parser.add_argument("paths", nargs="*", default=["tests"])
    args = parser.parse_args()
    for path in discover(
        tuple(Path(value) for value in args.paths),
        node_count=args.nodes,
        excluded=tuple(args.exclude_test_path),
    ):
        print(path)
