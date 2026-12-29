"""Estimate local GPU file costs without importing test modules or CUDA.

These hints balance external CI partitions; pytest collection and the native
scheduler remain authoritative for case selection, resources and execution.
"""

from __future__ import annotations

import ast
import json
import math
import os
from collections.abc import Iterable, Iterator
from pathlib import Path

from .estimates import EstimateBook
from .distributed import has_fixed_rendezvous
from .gpu_resources import GpuResources


def _parametrize_values(marker: ast.Call) -> ast.expr | None:
    if len(marker.args) >= 2 and not any(
        isinstance(argument, ast.Starred) for argument in marker.args[:2]
    ):
        return marker.args[1]
    return next((kw.value for kw in marker.keywords if kw.arg == "argvalues"), None)


def _parameter_count(markers: list[ast.expr]) -> int:
    count = 1
    for mark in markers:
        if not (
            isinstance(mark, ast.Call)
            and isinstance(mark.func, ast.Attribute)
            and mark.func.attr == "parametrize"
        ):
            continue
        values = _parametrize_values(mark)
        if (
            isinstance(values, ast.Call)
            and isinstance(values.func, ast.Name)
            and values.func.id == "gpu_cases"
            and values.args
        ):
            values = values.args[0]
        if isinstance(values, (ast.List, ast.Tuple)):
            count *= len(values.elts)
    return max(1, count)


def _pytest_mark_name(marker: ast.expr) -> str | None:
    mark = marker.func if isinstance(marker, ast.Call) else marker
    if (
        isinstance(mark, ast.Attribute)
        and isinstance(mark.value, ast.Attribute)
        and mark.value.attr == "mark"
    ):
        return mark.attr
    return None


def _selection_mode(markers: list[ast.expr], inherited: bool | None) -> bool | None:
    """Return local-distributed, ordinary, or unknown (None) for static marks."""
    modes = []
    unknown = False
    for marker in markers:
        for node in ast.walk(marker):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "gpu_resources"
            ):
                try:
                    if node.args or any(kw.arg is None for kw in node.keywords):
                        raise ValueError("dynamic declaration")
                    resources = GpuResources(
                        **{kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
                    )
                    modes.append(resources.serial and 1 in resources.nodes)
                except (TypeError, ValueError):
                    modes.append(None)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "gpu_cases"
            ):
                unknown = True
            elif isinstance(node, ast.keyword) and node.arg in {None, "marks"}:
                # Per-parameter marks cannot determine the whole function's mode.
                unknown = True
        mark = _pytest_mark_name(marker)
        if mark is None:
            unknown = True
        if mark == "parametrize" and isinstance(marker, ast.Call):
            values = _parametrize_values(marker)
            unknown |= not isinstance(values, (ast.List, ast.Tuple)) or any(
                isinstance(value, (ast.Name, ast.Call, ast.Starred))
                for value in values.elts
            )
    if unknown or None in modes:
        return None
    return any(modes) if modes else inherited


def _scope_statements(
    nodes: Iterable[ast.AST], conditional: bool = False
) -> Iterator[tuple[ast.stmt, bool]]:
    """Walk control-flow bodies within one lexical scope."""
    for node in nodes:
        if isinstance(node, ast.stmt):
            yield node, conditional
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, (ast.stmt, ast.ExceptHandler, ast.match_case)):
            yield from _scope_statements(ast.iter_child_nodes(node), conditional=True)


def _pytestmark_declarations(
    statements: Iterable[tuple[ast.stmt, bool]],
) -> Iterator[tuple[list[ast.expr], bool]]:
    for node, conditional in statements:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(
            isinstance(target, ast.Name) and target.id == "pytestmark"
            for target in targets
        ):
            value = node.value
            if value is None:
                continue
            yield (
                list(value.elts)
                if isinstance(value, (ast.List, ast.Tuple))
                else [value],
                conditional,
            )


def _functions(
    tree: ast.Module | ast.ClassDef,
    prefix: str = "",
    inherited: bool | None = False,
    inherited_cases: int = 1,
) -> Iterator[tuple[str, int]]:
    statements = list(_scope_statements(tree.body))
    mode = inherited
    mark_cases = 1
    for markers, conditional in _pytestmark_declarations(statements):
        declared_mode = _selection_mode(markers, inherited)
        declared_cases = _parameter_count(markers)
        if conditional:
            # Without evaluating the condition, either mark state may apply.
            mode = mode if mode == declared_mode else None
            mark_cases = max(mark_cases, declared_cases)
        else:
            mode, mark_cases = declared_mode, declared_cases
    scope_cases = inherited_cases * mark_cases
    for node, _ in statements:
        if isinstance(node, ast.ClassDef):
            yield from _functions(
                node,
                prefix + node.name + "::",
                _selection_mode(
                    node.decorator_list, None if node.bases or node.keywords else mode
                ),
                scope_cases * _parameter_count(node.decorator_list),
            )
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")
            and _selection_mode(node.decorator_list, mode) is not False
        ):
            yield (
                prefix + node.name,
                scope_cases * _parameter_count(node.decorator_list),
            )


def _gpu_width(tree: ast.Module, capacity: int) -> int:
    counts = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef)) and any(
            _pytest_mark_name(marker) is None
            for markers, _ in _pytestmark_declarations(_scope_statements(node.body))
            for marker in markers
        ):
            return capacity
        if isinstance(node, ast.Attribute) and node.attr in {
            "node_exclusive",
            "host_memory_heavy",
        }:
            return capacity
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute) and node.func.attr == "gpu_resources":
            value = next((kw.value for kw in node.keywords if kw.arg == "count"), None)
            if (
                not isinstance(value, ast.Constant)
                or type(value.value) is not int
                or value.value < 1
            ):
                return capacity
            counts.append(value.value)
        elif isinstance(node.func, ast.Name) and node.func.id == "gpu_cases":
            try:
                values = ast.literal_eval(node.args[0])
                index = next(
                    (
                        ast.literal_eval(kw.value)
                        for kw in node.keywords
                        if kw.arg == "index"
                    ),
                    None,
                )
                for value in values:
                    count = value if index is None else value[index]
                    if type(count) is not int or count < 1:
                        return capacity
                    counts.append(count)
            except (ValueError, TypeError, IndexError, KeyError):
                return capacity
    # Mixed and dynamic declarations use a conservative whole-file width.
    return min(capacity, max(counts, default=capacity))


def _timing_source(path: Path) -> str:
    """Match repository-relative timing rows while retaining paths outside it."""
    absolute = Path(os.path.abspath(path))
    root = Path.cwd()
    if absolute.is_relative_to(root):
        return absolute.relative_to(root).as_posix()
    return path.as_posix()


def file_costs(
    paths: list[Path],
    estimates: EstimateBook,
    capacity: int,
    *,
    packing: bool = True,
    default_case_seconds: float = 1,
    default_source_overhead_seconds: float = 30,
) -> dict[str, dict[str, float | int]]:
    if (
        capacity < 1
        or not math.isfinite(default_case_seconds)
        or default_case_seconds <= 0
        or not math.isfinite(default_source_overhead_seconds)
        or default_source_overhead_seconds < 0
    ):
        raise ValueError("invalid file cost configuration")
    costs = {}
    for path in paths:
        source = _timing_source(path)
        tree = ast.parse(path.read_bytes(), filename=str(path))
        seconds, observed, cases = 0.0, 0, 0
        static_cases: dict[str, int] = {}
        for function, count in _functions(tree):
            # Alternative definitions can share a node ID and timing rows.
            static_cases[function] = max(static_cases.get(function, 0), count)
        for function, count in static_cases.items():
            duration, measured = estimates.function_runtime_seconds(
                source + "::" + function, count, default_case_seconds
            )
            seconds += duration
            observed += measured
            cases += max(count, measured)
        seconds = max(
            0.001,
            seconds
            + estimates.overhead_ms_runtime(source, default_source_overhead_seconds)
            / 1000,
        )
        width = _gpu_width(tree, capacity) if packing else capacity
        costs[path.as_posix()] = dict(
            seconds=seconds,
            gpu_seconds=seconds * width,
            gpu_width=width,
            measured_cases=observed,
            estimated_cases=cases,
        )
    return costs


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--duration-estimates", type=Path)
    parser.add_argument("--overhead-estimates", type=Path)
    parser.add_argument("--default-case-seconds", type=float, default=1)
    parser.add_argument("--default-source-overhead-seconds", type=float, default=30)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    for path in (args.duration_estimates, args.overhead_estimates):
        if path is not None and not path.is_file():
            parser.error(f"estimate file does not exist: {path}")
    # Static hints cannot rule out torchrun. Leave actual launcher validation
    # to the runner, and use a whole-allocation estimate for malformed prefixes.
    try:
        packing = not args.serial and not has_fixed_rendezvous(uses_torchrun=True)
    except ValueError:
        packing = False
    print(
        json.dumps(
            file_costs(
                args.paths,
                EstimateBook.from_files(
                    args.duration_estimates,
                    args.overhead_estimates,
                    source_files=frozenset(_timing_source(path) for path in args.paths),
                ),
                args.capacity,
                packing=packing,
                default_case_seconds=args.default_case_seconds,
                default_source_overhead_seconds=args.default_source_overhead_seconds,
            ),
            sort_keys=True,
        )
    )
