"""Deterministic path and AST rules for Bot Run Request Check."""

from __future__ import annotations

import ast
from contextlib import closing
import io
import json
import re
import tokenize

EXPERIMENTAL_ROOTS = ("flashinfer/experimental/", "tests/experimental/")
BENCHMARK_ROOTS = ("benchmarks/",)
CPU_TEST_ROOTS = ("tests/cpu/",)
# CI controllers and their CPU tests are separate from the GPU test payloads.
CI_TOOLING_ROOTS = (
    "scripts/infra/pr_checks/",
    "scripts/infra/test_sharding/",
    "scripts/infra/tests/",
    "tests/infra/test_sharding/",
    "ci/scripts/",
    "ci/tests/",
)
CI_TOOLING_FILES = frozenset(
    {
        "ci/validate_cuda_versions.py",
        "scripts/infra/check_pr_api_diff.py",
        "scripts/infra/check_pr_document.py",
        "scripts/infra/check_requirements.py",
        "scripts/infra/codeowner_analyzer.py",
        "scripts/infra/collect_ninja_diagnostics.py",
        "scripts/infra/find_marked_tests.py",
        "scripts/infra/guardword_hooks.py",
        "scripts/infra/print_jit_cache_summary.py",
        "scripts/infra/rebuild_test_duration_estimates.py",
        "scripts/infra/run_with_output_watchdog.py",
        "scripts/infra/summarize_jit_builds.py",
        "scripts/infra/update_whl_index.py",
        "tests/infra/test_whl_index.py",
    }
)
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


def is_ci_tooling(path) -> bool:
    return (
        isinstance(path, str)
        and not path.endswith(STABLE_CUDA_CPP_EXTENSIONS)
        and (path.startswith(CI_TOOLING_ROOTS) or path in CI_TOOLING_FILES)
    )


def is_devcontainer_config(path) -> bool:
    return (
        isinstance(path, str)
        and path.startswith(".devcontainer/")
        and path.endswith("/devcontainer.json")
    )


def ci_metadata_change(before, after) -> bool:
    """Prove that a devcontainer change only forwards guardword configuration."""

    def unique_object(items):
        value = dict(items)
        if len(value) != len(items):
            raise ValueError("Duplicate JSON key")
        return value

    def reject_constant(value):
        raise ValueError(f"Non-JSON constant: {value}")

    try:
        documents = [
            json.loads(
                source, object_pairs_hook=unique_object, parse_constant=reject_constant
            )
            for source in (before, after)
        ]
        for document in documents:
            if not isinstance(document, dict):
                return False
            for key in ("containerEnv", "remoteEnv"):
                if key not in document:
                    continue
                environment = document[key]
                if not isinstance(environment, dict):
                    return False
                if "FLASHINFER_SCAN_REPO_URL" in environment and not isinstance(
                    environment["FLASHINFER_SCAN_REPO_URL"], str
                ):
                    return False
                environment.pop("FLASHINFER_SCAN_REPO_URL", None)
                if not environment:
                    document.pop(key, None)
        return json.dumps(documents[0], sort_keys=True) == json.dumps(
            documents[1], sort_keys=True
        )
    except (ValueError, TypeError, UnicodeError):
        return False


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


# Repository governance, legal/attribution, and GitHub-only paths that do not
# require an internal `/bot run` GPU pipeline.
REPO_DOC_NAMES = frozenset(
    {
        "codeowners",
        "license",
        "notice",
        "copying",
        "authors",
        "readme",
        "changelog",
        "citation.cff",
    }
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
    if path.startswith(".github/"):
        return True
    lower = path.lower()
    if lower.endswith(DOC_EXTENSIONS):
        return True
    if path.startswith("docs/") and (
        lower.endswith(DOC_ASSET_EXTENSIONS) or lower == "docs/codeowners"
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


def _content_exempt_paths(changed, read_python_sources) -> set[str]:
    candidates = {
        item["filename"]
        for item in changed
        if not all(is_deterministic_exempt_path(p) for p in changed_paths(item))
        and isinstance(item.get("filename"), str)
        and (
            item["filename"].endswith(".py") or is_devcontainer_config(item["filename"])
        )
        and item.get("status") == "modified"
        and not item.get("previous_filename")
    }
    if not candidates or read_python_sources is None:
        return set()
    matched = set()
    with closing(read_python_sources(candidates)) as sources:
        for path, (before, after) in sources:
            compare = (
                ci_metadata_change
                if is_devcontainer_config(path)
                else python_documentation_change
            )
            if compare(before, after):
                matched.add(path)
    return matched


def is_version_change(item):
    """Only a complete, one-line version.txt replacement is metadata-only."""
    version = r"[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+|\.(?:post|dev)[0-9]+)?"
    return (
        item.get("filename") == "version.txt"
        and item.get("status") == "modified"
        and not item.get("previous_filename")
        and item.get("additions") == item.get("deletions") == 1
        and re.fullmatch(
            rf"@@ -1 \+1 @@\n-{version}\n\+{version}\n?", (item.get("patch") or "")
        )
        is not None
    )


def classify_deterministic(
    changed: list[dict],
    expected_count: int | None,
    read_python_sources=None,
) -> dict | None:
    """Return a proved policy decision, or None when no exemption is established."""
    if not changed:
        return None

    # Keep this gate's C++ path policy separate from AI-scope evidence policy.
    def experimental_path(path):
        return is_experimental(path) or (
            isinstance(path, str) and path.startswith(EXPERIMENTAL_CUDA_CPP_ROOTS)
        )

    def exempt_path(path):
        return (
            is_deterministic_exempt_path(path)
            or experimental_path(path)
            or is_ci_tooling(path)
        )

    # Stable CUDA/C++ edits unambiguously require GPU verification regardless of
    # whether other files are exempt or the file list is truncated. For renames,
    # both old and new paths must be stable CUDA/C++; moves across stable and
    # experimental trees remain unmatched.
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

    # Prove content-only exemptions for the remaining files.
    version_paths = {item["filename"] for item in changed if is_version_change(item)}
    non_exempt_items = [
        item
        for item in changed
        if item.get("filename") not in version_paths
        and not all(exempt_path(p) for p in changed_paths(item))
    ]
    py_doc_only = set()
    ci_metadata_only = set()
    if non_exempt_items:
        # Every remaining file needs complete, immutable content comparison.
        if not all(
            isinstance(item.get("filename"), str)
            and (
                item["filename"].endswith(".py")
                or is_devcontainer_config(item["filename"])
            )
            and item.get("status") == "modified"
            and not item.get("previous_filename")
            for item in non_exempt_items
        ):
            return None
        proved = _content_exempt_paths(non_exempt_items, read_python_sources)
        if proved != {item["filename"] for item in non_exempt_items}:
            return None
        py_doc_only = {path for path in proved if path.endswith(".py")}
        ci_metadata_only = proved - py_doc_only

    # Every file is deterministically exempt. Choose the most specific classification.
    all_paths = [path for item in changed for path in changed_paths(item)]
    file_list = [item["filename"] for item in changed]
    if version_paths:
        return {
            "classification": "experimental_only"
            if any(experimental_path(path) for path in all_paths)
            else "cpu_only",
            "reason": "Only version metadata and deterministically exempt paths changed.",
            "evidence_paths": file_list[:30],
            "case_gap": "",
            "targets": [],
        }

    # Pure docs / Python comment+docstring-only edits take priority.
    if all(is_documentation(path) or path in py_doc_only for path in all_paths):
        return {
            "classification": "docs_only",
            "reason": "Only documentation, comments, or docstrings changed.",
            "evidence_paths": file_list[:30],
            "case_gap": "",
            "targets": [],
        }

    has_experimental = any(experimental_path(path) for path in all_paths)
    has_benchmark = any(is_benchmark(path) for path in all_paths)
    has_cpu_test = any(
        is_cpu_test(path) or is_ci_tooling(path) or path in ci_metadata_only
        for path in all_paths
    )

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
            "reason": "Changes are confined to CI tooling/metadata, CPU-only tests, and documentation.",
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


def classify_bot_run(changed, expected_count, read_python_sources=None):
    """A complete policy decision with no inference-service fallback."""
    if not changed and expected_count == 0:
        return {
            "classification": "cpu_only",
            "reason": "The complete PR diff contains no changed files.",
            "evidence_paths": [],
            "targets": [],
            "case_gap": "",
        }
    decision = classify_deterministic(changed, expected_count, read_python_sources)
    if decision is not None:
        return decision
    return {
        "classification": "bot_required",
        "reason": "Changes do not match a deterministic bot-run exemption.",
        "evidence_paths": [item["filename"] for item in changed][:30],
        "targets": [],
        "case_gap": "",
    }
