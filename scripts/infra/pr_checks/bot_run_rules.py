"""Deterministic path and AST rules for Bot Run Request Check."""

from __future__ import annotations

import ast
from contextlib import closing
import io
import re
import tokenize

EXPERIMENTAL_ROOTS = ("flashinfer/experimental/", "tests/experimental/")
BENCHMARK_ROOTS = ("benchmarks/",)
CPU_TEST_ROOTS = ("tests/cpu/",)
STABLE_CUDA_CPP_ROOTS = ("include/flashinfer/", "csrc/")
EXPERIMENTAL_CUDA_CPP_ROOTS = (
    "csrc/experimental/",
    "include/flashinfer/experimental/",
)
STABLE_CUDA_CPP_EXTENSIONS = (
    ".cu",
    ".cuh",
    ".cpp",
    ".cc",
    ".cxx",
    ".h",
    ".hpp",
    ".ptx",
    ".sass",
)


def is_experimental(path) -> bool:
    return isinstance(path, str) and path.startswith(EXPERIMENTAL_ROOTS)


def is_benchmark(path) -> bool:
    return isinstance(path, str) and path.startswith(BENCHMARK_ROOTS)


def is_cpu_test(path) -> bool:
    return isinstance(path, str) and path.startswith(CPU_TEST_ROOTS)


DOC_EXTENSIONS = (".md", ".rst")
DOC_ASSET_EXTENSIONS = (
    ".md",
    ".rst",
    ".txt",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".pdf",
    ".css",
    ".html",
    ".bib",
    ".ico",
)


# Non-executable repository docs, legal/attribution files, and GitHub
# community-health metadata. Executable `.github/` trees (`workflows/`,
# `actions/`, etc.) are excluded so CI/build changes still get full review.
GITHUB_DOC_ROOTS = (
    ".github/ISSUE_TEMPLATE/",
    ".github/PULL_REQUEST_TEMPLATE/",
    ".github/DISCUSSION_TEMPLATE/",
)
GITHUB_DOC_FILES = frozenset(
    {
        "CODEOWNERS",
        ".github/CODEOWNERS",
        "docs/CODEOWNERS",
        ".github/labeler.yml",
        ".github/labeler.yaml",
        ".github/FUNDING.yml",
        ".github/CITATION.cff",
        "CITATION.cff",
    }
)
REPO_DOC_NAMES = frozenset(
    {"license", "notice", "copying", "authors", "readme", "changelog"}
)
CODE_EXTENSIONS = (
    ".py",
    ".sh",
    ".bash",
    ".js",
    ".ts",
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".cmake",
)


def is_documentation(path) -> bool:
    if not isinstance(path, str):
        return False
    lower = path.lower()
    if lower.endswith(DOC_EXTENSIONS):
        return True
    if path.startswith("docs/") and lower.endswith(DOC_ASSET_EXTENSIONS):
        return True
    if path in GITHUB_DOC_FILES:
        return True
    if path.startswith(GITHUB_DOC_ROOTS) and lower.endswith(
        (".md", ".rst", ".txt", ".yml", ".yaml")
    ):
        return True
    if "/" not in path or path.startswith("licenses/"):
        base = lower.rsplit("/", 1)[-1]
        if base in REPO_DOC_NAMES or (
            path.startswith("licenses/") and base.endswith((".txt", ".md", ".rst"))
        ):
            return True
        if any(base.startswith(f"{name}.") for name in REPO_DOC_NAMES):
            return not base.endswith(CODE_EXTENSIONS)
    return False


def is_deterministic_exempt_path(path) -> bool:
    return (
        is_documentation(path)
        or is_benchmark(path)
        or is_experimental(path)
        or is_cpu_test(path)
    )


def is_stable_cuda_cpp(path) -> bool:
    """True only for unambiguous stable CUDA/C++ source, header, or PTX files.

    Requires BOTH a stable CUDA/C++ directory (csrc/ or include/flashinfer/,
    excluding their experimental/ subtrees) AND a CUDA/C++ extension.
    """
    if not isinstance(path, str):
        return False
    return (
        path.startswith(STABLE_CUDA_CPP_ROOTS)
        and not path.startswith(EXPERIMENTAL_CUDA_CPP_ROOTS)
        and path.endswith(STABLE_CUDA_CPP_EXTENSIONS)
    )


def changed_paths(item: dict) -> tuple:
    previous = item.get("previous_filename")
    return (item.get("filename"), previous) if previous else (item.get("filename"),)


def python_documentation_change(before, after) -> bool:
    def comparable(source):
        tree = ast.parse(source, type_comments=True)
        docstring_containers = (
            ast.Module,
            ast.ClassDef,
            ast.FunctionDef,
            ast.AsyncFunctionDef,
        )
        for node in ast.walk(tree):
            if (
                isinstance(node, docstring_containers)
                and ast.get_docstring(node) is not None
            ):
                node.body.pop(0)
        if isinstance(source, str):
            source = source.encode()
        directives = [
            token.string
            for token in tokenize.tokenize(io.BytesIO(source).readline)
            if token.type == tokenize.COMMENT
            and re.match(
                r"#\s*(?:!|///|.*coding[:=]|(?:type|noqa|ruff|fmt|pragma|cython|pyright|mypy|doctest)\b)",
                token.string,
                re.IGNORECASE,
            )
        ]
        return ast.dump(tree), directives

    try:
        return comparable(before) == comparable(after)
    except (SyntaxError, UnicodeError, ValueError, tokenize.TokenError):
        return False


def _python_doc_only_paths(changed, read_python_sources) -> set[str]:
    candidates = {
        item["filename"]
        for item in changed
        if not all(is_deterministic_exempt_path(p) for p in changed_paths(item))
        and isinstance(item.get("filename"), str)
        and item["filename"].endswith(".py")
        and item.get("status") == "modified"
        and not item.get("previous_filename")
    }
    if not candidates or read_python_sources is None:
        return set()
    matched = set()
    with closing(read_python_sources(candidates)) as sources:
        for path, (before, after) in sources:
            if python_documentation_change(before, after):
                matched.add(path)
    return matched


def classify_deterministic(
    changed: list[dict],
    expected_count: int | None,
    read_python_sources=None,
) -> dict | None:
    """Return a deterministic impact decision, or None to fall back to LLM."""
    if not changed:
        return None

    # Stable CUDA/C++ edits unambiguously require GPU verification regardless of
    # whether other files are exempt or the file list is truncated. For renames,
    # both old and new paths must be stable CUDA/C++; moves across stable and
    # experimental trees fall through to the LLM.
    cuda_cpp_paths = [
        item["filename"]
        for item in changed
        if changed_paths(item)
        and all(is_stable_cuda_cpp(path) for path in changed_paths(item))
    ]
    if cuda_cpp_paths:
        return {
            "classification": "gpu_required",
            "reason": "Stable CUDA/C++ source or header changes require GPU verification.",
            "evidence_paths": cuda_cpp_paths[:30],
            "case_gap": "",
            "targets": [],
        }

    # Never grant an exemption from an incomplete file list.
    if expected_count is not None and len(changed) != expected_count:
        return None

    # Check whether every non-path-exempt file is a pure Python docstring/comment edit.
    non_exempt_items = [
        item
        for item in changed
        if not all(is_deterministic_exempt_path(p) for p in changed_paths(item))
    ]
    py_doc_only = set()
    if non_exempt_items:
        # Only fetch Python sources if every non-exempt item is a modified .py file.
        if not all(
            isinstance(item.get("filename"), str)
            and item["filename"].endswith(".py")
            and item.get("status") == "modified"
            and not item.get("previous_filename")
            for item in non_exempt_items
        ):
            return None
        py_doc_only = _python_doc_only_paths(non_exempt_items, read_python_sources)
        if len(py_doc_only) != len(non_exempt_items):
            return None

    # Every file is deterministically exempt. Choose the most specific classification.
    all_paths = [path for item in changed for path in changed_paths(item)]
    file_list = [item["filename"] for item in changed]

    # Pure docs / Python comment+docstring-only edits take priority.
    if all(is_documentation(path) or path in py_doc_only for path in all_paths):
        return {
            "classification": "docs_only",
            "reason": "Only documentation, comments, or docstrings changed.",
            "evidence_paths": file_list[:30],
            "case_gap": "",
            "targets": [],
        }

    has_experimental = any(is_experimental(path) for path in all_paths)
    has_benchmark = any(is_benchmark(path) for path in all_paths)
    has_cpu_test = any(is_cpu_test(path) for path in all_paths)

    # Check if modified .py files inside experimental paths were pure doc edits
    # so doc-only edits keep docs_only priority without experimental guidance.
    if has_experimental and read_python_sources is not None:
        non_doc_items = [
            item
            for item in changed
            if not all(is_documentation(p) for p in changed_paths(item))
        ]
        if non_doc_items and all(
            isinstance(item.get("filename"), str)
            and item["filename"].endswith(".py")
            and item.get("status") == "modified"
            and not item.get("previous_filename")
            for item in non_doc_items
        ):
            remaining_py_paths = {
                item["filename"] for item in non_doc_items
            } - py_doc_only
            matched = set(py_doc_only)
            if remaining_py_paths:
                with closing(read_python_sources(remaining_py_paths)) as sources:
                    for path, (before, after) in sources:
                        if python_documentation_change(before, after):
                            matched.add(path)
            if matched == {item["filename"] for item in non_doc_items}:
                return {
                    "classification": "docs_only",
                    "reason": "Only documentation, comments, or docstrings changed.",
                    "evidence_paths": file_list[:30],
                    "case_gap": "",
                    "targets": [],
                }

    if has_experimental:
        return {
            "classification": "experimental_only",
            "reason": "Changes are confined to experimental paths and exempt docs/benchmarks/CPU tests.",
            "evidence_paths": file_list[:30],
            "case_gap": "",
            "targets": [],
        }
    if has_benchmark and not has_cpu_test:
        return {
            "classification": "benchmark_only",
            "reason": "Changes are confined to benchmarks and documentation.",
            "evidence_paths": file_list[:30],
            "case_gap": "",
            "targets": [],
        }
    if has_cpu_test and not has_benchmark:
        return {
            "classification": "cpu_only",
            "reason": "Changes are confined to CPU-only tests and documentation.",
            "evidence_paths": file_list[:30],
            "case_gap": "",
            "targets": [],
        }
    return {
        "classification": "cpu_only",
        "reason": "Changes are confined to benchmarks, CPU-only tests, and documentation.",
        "evidence_paths": file_list[:30],
        "case_gap": "",
        "targets": [],
    }
