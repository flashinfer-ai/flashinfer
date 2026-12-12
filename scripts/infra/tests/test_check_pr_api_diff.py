from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import check_pr_api_diff as api_diff  # noqa: E402
from pr_checks import git_compare  # noqa: E402


def api_function(signature: str) -> api_diff.ApiFunction:
    source = textwrap.dedent(
        f"""
        @flashinfer_api
        {signature}:
            pass
        """
    )
    return api_diff.extract_public_apis("flashinfer/example.py", source)["api"]


def class_source(name: str, signature: str) -> str:
    return textwrap.dedent(
        f"""
        class {name}:
            @flashinfer_api
            {signature}:
                pass
        """
    )


def run_git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args],
        cwd=repo,
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


def commit_snapshot(repo: Path, files: dict[str, str], message: str) -> str:
    for child in repo.iterdir():
        if child.name == ".git":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()

    for relative_path, source in files.items():
        path = repo / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")

    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "-m", message)
    return run_git(repo, "rev-parse", "HEAD")


@contextmanager
def working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def compare_snapshots(
    base_files: dict[str, str], head_files: dict[str, str]
) -> list[api_diff.PrFinding]:
    with tempfile.TemporaryDirectory() as directory:
        repo = Path(directory)
        run_git(repo, "init", "-q")
        run_git(repo, "config", "user.name", "API checker test")
        run_git(repo, "config", "user.email", "api-checker@example.com")
        base = commit_snapshot(repo, base_files, "base")
        head = commit_snapshot(repo, head_files, "head")
        with working_directory(repo):
            return api_diff.check(base, head)


class PrComparisonTest(unittest.TestCase):
    @contextmanager
    def repository(
        self,
        *,
        sync_main: bool,
        change_pr_api: bool,
        add_undocumented_apis: bool = False,
    ) -> Iterator[tuple[Path, str, str, str, str]]:
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            run_git(repo, "init", "-q", "-b", "main")
            run_git(repo, "config", "user.name", "API checker test")
            run_git(repo, "config", "user.email", "api-checker@example.com")
            source = (
                "@flashinfer_api\ndef api(*, mode: str = 'old') -> None:\n    pass\n"
            )
            files = {
                "flashinfer/main_api.py": source,
                "flashinfer/pr_api.py": source,
            }
            if add_undocumented_apis:
                files["docs/api/example.rst"] = (
                    ".. currentmodule:: flashinfer.main_api\n\n"
                    ".. autofunction:: api\n\n"
                    ".. currentmodule:: flashinfer.pr_api\n\n"
                    ".. autofunction:: api\n"
                )
            stale_base = commit_snapshot(repo, files, "initial main")
            run_git(repo, "checkout", "-q", "-b", "pr")
            pr_files = {**files, "packaging.txt": "PR packaging fix\n"}
            if change_pr_api:
                pr_files["flashinfer/pr_api.py"] = source.replace("'old'", "'new'")
                if add_undocumented_apis:
                    pr_files["flashinfer/pr_api.py"] += (
                        "\n@flashinfer_api\ndef pr_added() -> None:\n"
                        '    """Run the PR operation."""\n    pass\n'
                    )
            commit_snapshot(repo, pr_files, "PR changes")
            run_git(repo, "checkout", "-q", "main")
            main_files = {
                **files,
                "flashinfer/main_api.py": source.replace("'old'", "'new'"),
            }
            if add_undocumented_apis:
                main_files["flashinfer/main_api.py"] += (
                    "\n@flashinfer_api\ndef main_added() -> None:\n"
                    '    """Run the main operation."""\n    pass\n'
                )
            target = commit_snapshot(repo, main_files, "unrelated main API change")
            run_git(repo, "checkout", "-q", "pr")
            if sync_main:
                run_git(repo, "merge", "--no-ff", "main", "-m", "sync main")
            pr_head = run_git(repo, "rev-parse", "HEAD")
            run_git(repo, "checkout", "-q", "main")
            run_git(repo, "merge", "--no-ff", "pr", "-m", "PR test merge")
            merge = run_git(repo, "rev-parse", "HEAD")
            yield repo, stale_base, target, pr_head, merge

    def test_main_sync_does_not_introduce_pr_api_findings(self) -> None:
        with self.repository(sync_main=True, change_pr_api=False) as snapshot:
            repo, stale_base, target, pr_head, merge = snapshot
            with working_directory(repo):
                self.assertEqual(len(api_diff.check(stale_base, pr_head)), 1)
                base, head = git_compare.resolve_pr_comparison(merge, pr_head)
                self.assertEqual((base, head), (target, pr_head))
                self.assertEqual(api_diff.check(base, head), [])

    def test_own_api_changes_still_report_with_or_without_main_sync(self) -> None:
        for sync_main in (False, True):
            with (
                self.subTest(sync_main=sync_main),
                self.repository(sync_main=sync_main, change_pr_api=True) as snapshot,
            ):
                repo, _, _, pr_head, merge = snapshot
                with working_directory(repo):
                    base, head = git_compare.resolve_pr_comparison(merge, pr_head)
                    findings = api_diff.check(base, head)
                self.assertEqual(
                    [(f.check, f.path) for f in findings],
                    [("public_api_signature_changed", "flashinfer/pr_api.py")],
                )

    def test_reject_non_merge_and_mismatched_head(self) -> None:
        with self.repository(sync_main=True, change_pr_api=False) as snapshot:
            repo, stale_base, target, pr_head, merge = snapshot
            with working_directory(repo):
                with self.assertRaisesRegex(RuntimeError, "two-parent PR test merge"):
                    git_compare.resolve_pr_comparison(target, pr_head)
                with self.assertRaisesRegex(RuntimeError, "expected head"):
                    git_compare.resolve_pr_comparison(merge, stale_base)

    def test_static_documentation_filters_synced_main_findings(self) -> None:
        for change_pr_api in (False, True):
            with (
                self.subTest(change_pr_api=change_pr_api),
                self.repository(
                    sync_main=True,
                    change_pr_api=change_pr_api,
                    add_undocumented_apis=True,
                ) as snapshot,
            ):
                repo, stale_base, target, pr_head, merge = snapshot
                with working_directory(repo):
                    base, head = git_compare.resolve_pr_comparison(merge, pr_head)
                reports = {}
                for label, comparison_base in (
                    ("stale", stale_base),
                    ("aligned", base),
                ):
                    report = repo / f"{label}.json"
                    subprocess.run(
                        [
                            sys.executable,
                            str(SCRIPTS_DIR / "check_pr_document.py"),
                            "--base",
                            comparison_base,
                            "--head",
                            head,
                            "--report-json",
                            str(report),
                        ],
                        cwd=repo,
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    reports[label] = json.loads(report.read_text())

                main_message = (
                    "flashinfer.main_api.main_added is absent from docs/api/*.rst"
                )
                pr_message = "flashinfer.pr_api.pr_added is absent from docs/api/*.rst"
                self.assertIn(
                    main_message, [f["message"] for f in reports["stale"]["findings"]]
                )
                aligned = reports["aligned"]
                self.assertEqual((aligned["base"], aligned["head"]), (target, pr_head))
                self.assertEqual(
                    [f["message"] for f in aligned["findings"]],
                    [pr_message] if change_pr_api else [],
                )

    def test_cli_outputs_one_comparison_for_both_checkers(self) -> None:
        with self.repository(sync_main=True, change_pr_api=False) as snapshot:
            repo, stale_base, target, pr_head, _ = snapshot
            output = repo / "github-output"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "pr_checks/git_compare.py"),
                    "--head",
                    pr_head,
                    "--github-output",
                    str(output),
                ],
                cwd=repo,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(output.read_text(), f"base={target}\nhead={pr_head}\n")
            self.assertNotIn(stale_base, result.stdout)

    def test_trusted_scan_excludes_synced_main_and_preserves_own_changes(self) -> None:
        from pr_checks.api_gate import Context, Gate

        for sync_main in (False, True):
            for change_pr_api in (False, True):
                with (
                    self.subTest(sync_main=sync_main, change_pr_api=change_pr_api),
                    self.repository(
                        sync_main=sync_main, change_pr_api=change_pr_api
                    ) as snapshot,
                ):
                    repo, stale_base, target, pr_head, merge = snapshot
                    run_git(repo, "remote", "add", "origin", str(repo))
                    run_git(repo, "update-ref", "refs/pull/3/merge", merge)
                    run_git(repo, "checkout", "-q", "--detach", target)
                    gate = Gate(None, Context("org/repo", "1", {}))
                    pr = {
                        "number": 3,
                        "base": {"sha": stale_base},
                        "head": {"sha": pr_head},
                    }
                    with working_directory(repo):
                        report = gate.scan(pr)
                    self.assertEqual(report["execution_status"], "COMPLETE")
                    self.assertEqual(
                        [f["path"] for f in report["findings"]],
                        ["flashinfer/pr_api.py"] if change_pr_api else [],
                    )
                    self.assertEqual(run_git(repo, "rev-parse", "HEAD"), target)

    def test_trusted_scan_rejects_missing_or_mismatched_merge(self) -> None:
        from pr_checks.api_gate import Context, Gate

        for missing in (False, True):
            with (
                self.subTest(missing=missing),
                self.repository(sync_main=True, change_pr_api=False) as snapshot,
            ):
                repo, stale_base, target, pr_head, merge = snapshot
                run_git(repo, "remote", "add", "origin", str(repo))
                if not missing:
                    run_git(repo, "update-ref", "refs/pull/3/merge", merge)
                run_git(repo, "checkout", "-q", "--detach", target)
                gate = Gate(None, Context("org/repo", "1", {}))
                pr = {
                    "number": 3,
                    "base": {"sha": stale_base},
                    "head": {"sha": pr_head if missing else stale_base},
                }
                error = subprocess.CalledProcessError if missing else RuntimeError
                with working_directory(repo), self.assertRaises(error):
                    gate.scan(pr)
                self.assertFalse((repo / "reports/public-api.json").exists())


class SignatureCompatibilityTest(unittest.TestCase):
    def test_compatible_signature_changes(self) -> None:
        cases = (
            (
                "positional-only kind changed",
                "def api(value: int, /) -> None",
                "def api(value: int) -> None",
            ),
            (
                "return union widened without an opt-in input",
                "def api(value: int) -> int",
                "def api(value: int) -> int | str",
            ),
            (
                "return union widened with an opt-in input",
                "def api(value: int) -> tuple[int, int]",
                "def api(value: int, details: bool = False) -> tuple[int, int] | tuple[int, int, int]",
            ),
            (
                "return tuple member widens",
                "def api(value: int) -> tuple[int, str]",
                "def api(value: int, alternate: bool = False) -> tuple[int, Optional[str]]",
            ),
            (
                "fixed return tuple widens to variadic",
                "def api(value: int) -> tuple[int, int]",
                "def api(value: int, extra: bool = False) -> tuple[int, ...]",
            ),
            (
                "keyword-only insertion",
                "def api(value: int, *, first: int = 1, last: int = 2) -> None",
                "def api(value: int, *, first: int = 1, inserted: str = 'x', last: int = 2) -> None",
            ),
            (
                "keyword-only reorder and append",
                "def api(value: int, *, first: int = 1, last: int = 2) -> None",
                "def api(value: int, *, last: int = 2, first: int = 1, appended: bool = False) -> None",
            ),
            (
                "optional positional append",
                "def api(value: int) -> None",
                "def api(value: int, added: str = 'x') -> None",
            ),
            (
                "required parameter gains default",
                "def api(first: int, second: str) -> None",
                "def api(first: int = 1, second: str = 'x') -> None",
            ),
            (
                "positional-only parameter widens",
                "def api(value: Tensor, /) -> None",
                "def api(value: Optional[Tensor] = None, /) -> None",
            ),
            (
                "Optional annotation",
                "def api(value: Tensor) -> None",
                "def api(value: Optional[Tensor] = None) -> None",
            ),
            (
                "qualified Optional annotation",
                "def api(value: Tensor) -> None",
                "def api(value: typing.Optional[Tensor] = None) -> None",
            ),
            (
                "Union with None annotation",
                "def api(value: Tensor) -> None",
                "def api(value: Union[Tensor, None] = None) -> None",
            ),
            (
                "pipe union with None annotation",
                "def api(value: Tensor) -> None",
                "def api(value: Tensor | None = None) -> None",
            ),
            (
                "Literal gains a member",
                "def api(backend: Literal['a', 'b'] = 'a') -> None",
                "def api(backend: Literal['a', 'b', 'c'] = 'a') -> None",
            ),
            (
                "Literal gains a member, reordered and qualified",
                "def api(backend: Literal['a', 'b'] = 'a') -> None",
                "def api(backend: typing.Literal['c', 'b', 'a'] = 'a') -> None",
            ),
            (
                "single-member Literal widens",
                "def api(backend: Literal['a'] = 'a') -> None",
                "def api(backend: Literal['a', 'b'] = 'a') -> None",
            ),
            (
                "general union widening",
                "def api(value: int) -> None",
                "def api(value: int | str) -> None",
            ),
            (
                "keyword-only insertion after varargs",
                "def api(value: int, *args: object, last: int = 2) -> None",
                "def api(value: int, *args: object, added: str = 'x', last: int = 2) -> None",
            ),
            (
                "variadic tuple input widens",
                "def api(value: tuple[int, ...]) -> None",
                "def api(value: tuple[int | str, ...]) -> None",
            ),
        )

        for name, before, after in cases:
            with self.subTest(name):
                self.assertTrue(
                    api_diff.is_compatible_api(
                        api_function(before),
                        api_function(after),
                    )
                )

    def test_breaking_signature_changes(self) -> None:
        cases = (
            (
                "positional parameter removed",
                "def api(first: int, second: str) -> None",
                "def api(first: int) -> None",
            ),
            (
                "positional parameter renamed",
                "def api(first: int, second: str) -> None",
                "def api(renamed: int, second: str) -> None",
            ),
            (
                "positional parameters reordered",
                "def api(first: int, second: str) -> None",
                "def api(second: str, first: int) -> None",
            ),
            (
                "Literal loses a member",
                "def api(backend: Literal['a', 'b', 'c'] = 'a') -> None",
                "def api(backend: Literal['a', 'b'] = 'a') -> None",
            ),
            (
                "Literal member replaced",
                "def api(backend: Literal['a', 'b'] = 'a') -> None",
                "def api(backend: Literal['a', 'c'] = 'a') -> None",
            ),
            (
                "Literal default changes",
                "def api(backend: Literal['a', 'b'] = 'a') -> None",
                "def api(backend: Literal['a', 'b', 'c'] = 'c') -> None",
            ),
            (
                "Literal replaced by str",
                "def api(backend: Literal['a', 'b'] = 'a') -> None",
                "def api(backend: str = 'a') -> None",
            ),
            (
                "positional parameter inserted",
                "def api(first: int, second: str) -> None",
                "def api(first: int, inserted: bool = False, second: str = 'x') -> None",
            ),
            (
                "existing default changed",
                "def api(value: int = 1) -> None",
                "def api(value: int = 2) -> None",
            ),
            (
                "annotation narrowed",
                "def api(value: Optional[int] = None) -> None",
                "def api(value: int = 0) -> None",
            ),
            (
                "unrelated Optional attribute",
                "def api(value: Tensor) -> None",
                "def api(value: custom.Optional[Tensor] = None) -> None",
            ),
            (
                "new required keyword-only parameter",
                "def api(value: int) -> None",
                "def api(value: int, *, required: str) -> None",
            ),
            (
                "new named parameter before varargs",
                "def api(value: int, *args: object) -> None",
                "def api(value: int, added: str = 'x', *args: object) -> None",
            ),
            (
                "new named parameter before kwargs",
                "def api(value: int, **kwargs: object) -> None",
                "def api(value: int, added: str = 'x', **kwargs: object) -> None",
            ),
            (
                "new keyword-only parameter before kwargs",
                "def api(value: int, **kwargs: object) -> None",
                "def api(value: int, *, added: str = 'x', **kwargs: object) -> None",
            ),
            (
                "return annotation changed",
                "def api(value: int) -> int",
                "def api(value: int) -> str",
            ),
            (
                "return union narrowed",
                "def api(value: int) -> int | str",
                "def api(value: int) -> int",
            ),
            (
                "function became async",
                "def api(value: int) -> None",
                "async def api(value: int) -> None",
            ),
        )

        for name, before, after in cases:
            with self.subTest(name):
                self.assertFalse(
                    api_diff.is_compatible_api(
                        api_function(before),
                        api_function(after),
                    )
                )


class TypeAliasCompatibilityTest(unittest.TestCase):
    def test_module_local_alias_can_preserve_or_widen_an_annotation(self) -> None:
        base = {
            "flashinfer/example.py": textwrap.dedent(
                """
                @flashinfer_api
                def api(
                    backend: Literal["first", "second"] = "first",
                ) -> OldPlan:
                    pass
                """
            )
        }
        head = {
            "flashinfer/example.py": textwrap.dedent(
                """
                Backend = Literal["first", "second", "third"]

                @flashinfer_api
                def api(backend: Backend = "first") -> OldPlan:
                    pass
                """
            )
        }

        self.assertEqual(compare_snapshots(base, head), [])

    def test_module_local_alias_cannot_hide_narrowing(self) -> None:
        base = {
            "flashinfer/example.py": textwrap.dedent(
                """
                @flashinfer_api
                def api(backend: Literal["first", "second"] = "first") -> None:
                    pass
                """
            )
        }
        head = {
            "flashinfer/example.py": textwrap.dedent(
                """
                Backend = Literal["first"]

                @flashinfer_api
                def api(backend: Backend = "first") -> None:
                    pass
                """
            )
        }

        self.assertEqual(
            tuple(finding.check for finding in compare_snapshots(base, head)),
            ("public_api_signature_changed",),
        )

    def test_module_local_alias_return_widening_is_compatible(self) -> None:
        base = {
            "flashinfer/example.py": textwrap.dedent(
                """
                @flashinfer_api
                def api(value: int) -> OldPlan:
                    pass
                """
            )
        }
        head = {
            "flashinfer/example.py": textwrap.dedent(
                """
                Plan = Union[OldPlan, NewPlan]

                @flashinfer_api
                def api(value: int, fallback: bool = False) -> Plan:
                    pass
                """
            )
        }

        self.assertEqual(
            tuple(finding.check for finding in compare_snapshots(base, head)),
            (),
        )


class ClassReexportIntegrationTest(unittest.TestCase):
    def test_class_member_reexport_outcomes(self) -> None:
        base = {
            "flashinfer/public.py": class_source(
                "Exported",
                "def member(self, value: Tensor, *, mode: str = 'fast') -> None",
            )
        }
        compatible_target = class_source(
            "Target",
            "def member(self, value: Optional[Tensor] = None, *, mode: str = 'fast', metadata: object = None) -> None",
        )
        cases: tuple[tuple[str, dict[str, str], tuple[str, ...]], ...] = (
            (
                "direct compatible re-export",
                {
                    "flashinfer/public.py": "from flashinfer.impl import Target as Exported\n",
                    "flashinfer/impl.py": compatible_target,
                },
                (),
            ),
            (
                "duplicate identical re-export",
                {
                    "flashinfer/public.py": (
                        "from flashinfer.impl import Target as Exported\n"
                        "from flashinfer.impl import Target as Exported\n"
                    ),
                    "flashinfer/impl.py": compatible_target,
                },
                (),
            ),
            (
                "runtime-guarded re-export",
                {
                    "flashinfer/public.py": (
                        "if runtime_condition:\n"
                        "    from flashinfer.impl import Target as Exported\n"
                    ),
                    "flashinfer/impl.py": compatible_target,
                },
                (),
            ),
            (
                "TYPE_CHECKING-only re-export",
                {
                    "flashinfer/public.py": (
                        "from typing import TYPE_CHECKING\n\n"
                        "if TYPE_CHECKING:\n"
                        "    from flashinfer.impl import Target as Exported\n"
                    ),
                    "flashinfer/impl.py": compatible_target,
                },
                ("public_api_removed",),
            ),
            (
                "typing.TYPE_CHECKING-only re-export",
                {
                    "flashinfer/public.py": (
                        "import typing\n\n"
                        "if typing.TYPE_CHECKING:\n"
                        "    from flashinfer.impl import Target as Exported\n"
                    ),
                    "flashinfer/impl.py": compatible_target,
                },
                ("public_api_removed",),
            ),
            (
                "__main__-guarded re-export",
                {
                    "flashinfer/public.py": (
                        'if __name__ == "__main__":\n'
                        "    from flashinfer.impl import Target as Exported\n"
                    ),
                    "flashinfer/impl.py": compatible_target,
                },
                ("public_api_removed",),
            ),
            (
                "conflicting re-export",
                {
                    "flashinfer/public.py": (
                        "from flashinfer.first import Target as Exported\n"
                        "from flashinfer.second import Target as Exported\n"
                    ),
                    "flashinfer/first.py": compatible_target,
                    "flashinfer/second.py": compatible_target,
                },
                ("public_api_removed",),
            ),
            (
                "breaking target signature",
                {
                    "flashinfer/public.py": "from flashinfer.impl import Target as Exported\n",
                    "flashinfer/impl.py": class_source(
                        "Target",
                        "def member(self, renamed: Tensor, *, mode: str = 'fast') -> None",
                    ),
                },
                ("public_api_signature_changed",),
            ),
            (
                "missing target member",
                {
                    "flashinfer/public.py": "from flashinfer.impl import Target as Exported\n",
                    "flashinfer/impl.py": "class Target:\n    pass\n",
                },
                ("public_api_removed",),
            ),
        )

        for name, head, expected_checks in cases:
            with self.subTest(name):
                self.assertEqual(
                    tuple(finding.check for finding in compare_snapshots(base, head)),
                    expected_checks,
                )

    def test_exact_function_reexports_keep_working(self) -> None:
        base = {
            "flashinfer/public.py": textwrap.dedent(
                """
                @flashinfer_api
                def exported(value: int) -> None:
                    pass
                """
            )
        }
        head = {
            "flashinfer/public.py": "from flashinfer.impl import target as exported\n",
            "flashinfer/impl.py": textwrap.dedent(
                """
                @flashinfer_api
                def target(value: int) -> None:
                    pass
                """
            ),
        }

        self.assertEqual(compare_snapshots(base, head), [])


class ExperimentalTrackExclusionTest(unittest.TestCase):
    """The experimental track carries no compatibility guarantees, so it must
    stay out of the public-API diff (flashinfer/experimental/README.md)."""

    stable = textwrap.dedent(
        """
        @flashinfer_api
        def api(value: int) -> None:
            pass
        """
    )
    breaking = textwrap.dedent(
        """
        @flashinfer_api
        def api(renamed: int) -> None:
            pass
        """
    )

    def test_breaking_change_inside_experimental_is_ignored(self) -> None:
        base = {"flashinfer/experimental/feature/backend.py": self.stable}
        head = {"flashinfer/experimental/feature/backend.py": self.breaking}
        self.assertEqual(compare_snapshots(base, head), [])

    def test_experimental_module_deletion_is_ignored(self) -> None:
        # "flashinfer/core.py" is the unchanged anchor: a snapshot cannot be
        # empty, since git refuses a commit with nothing in it.
        base = {
            "flashinfer/core.py": self.stable,
            "flashinfer/experimental/feature/backend.py": self.stable,
        }
        head = {"flashinfer/core.py": self.stable}
        self.assertEqual(compare_snapshots(base, head), [])

    def test_new_experimental_api_is_ignored(self) -> None:
        base = {"flashinfer/core.py": self.stable}
        head = {
            "flashinfer/core.py": self.stable,
            "flashinfer/experimental/feature/backend.py": self.stable,
        }
        self.assertEqual(compare_snapshots(base, head), [])

    def test_experimental_decorator_in_core_is_ignored(self) -> None:
        # @flashinfer_experimental_api is not @flashinfer_api: experimental APIs
        # live in core modules but are not part of the versioned surface.
        experimental_api = textwrap.dedent(
            """
            @flashinfer_experimental_api
            def api(value: int) -> None:
                pass
            """
        )
        renamed = textwrap.dedent(
            """
            @flashinfer_experimental_api
            def api(renamed: int) -> None:
                pass
            """
        )
        self.assertEqual(
            compare_snapshots(
                {"flashinfer/core.py": experimental_api},
                {"flashinfer/core.py": renamed},
            ),
            [],
        )

    def test_move_from_core_into_experimental_is_a_removal(self) -> None:
        # Demoting a stable API to the experimental track drops it from the
        # public surface, so both the API and its module must still be reported.
        findings = compare_snapshots(
            {"flashinfer/core.py": self.stable},
            {"flashinfer/experimental/feature/backend.py": self.stable},
        )
        self.assertEqual(
            tuple(finding.check for finding in findings),
            ("public_api_removed", "public_module_moved"),
        )

    def test_reexport_from_experimental_is_a_removal(self) -> None:
        findings = compare_snapshots(
            {"flashinfer/core.py": self.stable},
            {
                "flashinfer/core.py": "from flashinfer.experimental.feature import api\n",
                "flashinfer/experimental/feature.py": self.stable,
            },
        )
        self.assertEqual(
            tuple(finding.check for finding in findings), ("public_api_removed",)
        )

    def test_graduation_out_of_experimental_reports_nothing(self) -> None:
        self.assertEqual(
            compare_snapshots(
                {"flashinfer/experimental/feature/backend.py": self.stable},
                {"flashinfer/core.py": self.stable},
            ),
            [],
        )


class LazyExportTableTest(unittest.TestCase):
    """Rows of ``_LAZY_EXPORTS`` in flashinfer/__init__.py are top-level exports."""

    eager = textwrap.dedent(
        """
        from . import facade
        from .impl import api
        """
    )
    lazy = textwrap.dedent(
        """
        _LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
            **{name: (".runtime", name) for name in sorted(_RUNTIME_NAMES)},
            "facade": (".facade", None),
            "api": (".impl", "api"),
            "renamed": ("flashinfer.impl", "api"),
            "outside": ("torch", "api"),
        }
        """
    )

    def test_rows_resolve_like_imports(self) -> None:
        self.assertEqual(
            api_diff.exported_names(self.lazy),
            {
                "facade": "flashinfer",
                "api": "flashinfer.impl",
                "renamed": "flashinfer.impl",
            },
        )

    def test_relative_and_absolute_spellings_agree(self) -> None:
        relative = (
            '_LAZY_EXPORTS = {"a": (".impl", "api"), "m": (".pkg.mod", None),'
            ' "up": ("..x", None)}'
        )
        absolute = (
            '_LAZY_EXPORTS = {"a": ("flashinfer.impl", "api"),'
            ' "m": ("flashinfer.pkg.mod", None)}'
        )
        self.assertEqual(
            api_diff.exported_names(relative), api_diff.exported_names(absolute)
        )
        self.assertEqual(
            api_diff.exported_names('_LAZY_EXPORTS = {"m": (".", None)}'),
            api_diff.exported_names('_LAZY_EXPORTS = {"m": ("flashinfer", None)}'),
        )

    def test_moving_names_into_rows_is_not_a_removal(self) -> None:
        impl = "@flashinfer_api\ndef api(value: int) -> None:\n    pass\n"
        base = {
            "flashinfer/__init__.py": self.eager,
            "flashinfer/impl.py": impl,
            "flashinfer/facade.py": "",
        }
        head = dict(base, **{"flashinfer/__init__.py": self.lazy})
        self.assertEqual(compare_snapshots(base, head), [])

    def test_dropping_a_row_is_a_removal(self) -> None:
        base = {"flashinfer/__init__.py": self.lazy, "flashinfer/facade.py": ""}
        head = {
            "flashinfer/__init__.py": self.lazy.replace(
                '    "facade": (".facade", None),\n', ""
            ),
            "flashinfer/facade.py": "",
        }
        findings = compare_snapshots(base, head)
        self.assertEqual(
            [
                (f.check, f.message)
                for f in findings
                if f.check == "public_export_removed"
            ],
            [
                (
                    "public_export_removed",
                    "Public top-level export `facade` was removed.",
                )
            ],
        )


class ListApisExperimentalExclusionTest(unittest.TestCase):
    """scripts/list_apis.sh feeds the release API diff and applies the same rule."""

    script = SCRIPTS_DIR.parent / "list_apis.sh"

    @unittest.skipUnless(shutil.which("rg"), "list_apis.sh requires ripgrep")
    def test_experimental_track_excluded_unless_requested(self) -> None:
        sources = {
            "flashinfer/core.py": textwrap.dedent(
                """
                @flashinfer_api
                def stable_api(value: int) -> None:
                    pass


                @flashinfer_experimental_api
                def experimental_api(value: int) -> None:
                    pass
                """
            ),
            "flashinfer/experimental/feature/backend.py": textwrap.dedent(
                """
                @flashinfer_api
                def backend_entry(value: int) -> None:
                    pass
                """
            ),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative_path, source in sources.items():
                path = root / relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source, encoding="utf-8")

            def run(*flags: str) -> str:
                return subprocess.check_output(
                    ["bash", str(self.script), "-d", "-p", *flags, "flashinfer/"],
                    cwd=root,
                    text=True,
                )

            default = run()
            self.assertIn("def stable_api(", default)
            self.assertNotIn("def experimental_api(", default)
            self.assertNotIn("def backend_entry(", default)

            included = run("-x")
            for name in ("stable_api", "experimental_api", "backend_entry"):
                self.assertIn(f"def {name}(", included)


class CodeOwnerHintsTest(unittest.TestCase):
    def test_codeowners_matching(self):
        from pr_checks.api_codeowners import owners_for_paths

        rules = """* @global @flashinfer-bot
/flashinfer/ @core
/flashinfer/sampling.py @sampling @org/team # inline comment
/docs/* @docs
apps/ @apps
**/logs @logs
/apps/private
*.cu @cuda
!bad @invalid
[ab].py @invalid
"""
        cases = {
            "README.md": ["global"],
            "flashinfer/sampling.py": ["sampling", "org/team"],
            "flashinfer/sub/api.py": ["core"],
            "nested/flashinfer/sampling.py": ["global"],
            "docs/start.md": ["docs"],
            "docs/nested/start.md": ["global"],
            "nested/apps/api.py": ["apps"],
            "apps/private/api.py": [],
            "nested/logs/error.txt": ["logs"],
            "csrc/kernel.cu": ["cuda"],
            "Flashinfer/sampling.py": ["global"],
        }
        for path, owners in cases.items():
            with self.subTest(path=path):
                self.assertEqual(owners_for_paths(rules, [path]), owners)
        self.assertEqual(
            owners_for_paths(rules, ["flashinfer/sampling.py", "README.md"]),
            ["sampling", "org/team", "global"],
        )

    def test_owner_hints_require_non_author_human_maintain_admin(self):
        from pr_checks.api_gate import Context, Gate

        class API:
            def request(self, method, path):
                name = path.split("/")[-2]
                role, kind = {
                    "admin": ("admin", "User"),
                    "maintainer": ("maintain", "User"),
                    "writer": ("write", "User"),
                    "bot": ("admin", "Bot"),
                    "unknown": (None, "User"),
                }[name]
                # GitHub reports maintain as permission=write; role_name matters.
                return {
                    "role_name": role,
                    "permission": "write",
                    "user": {"login": name, "type": kind},
                }

        gate = Gate(API(), Context("org/repo", "42", {}))
        rules = "* @writer @admin @maintainer @bot @unknown @AUTHOR @org/team"
        self.assertEqual(
            gate.maintainer_hints(
                {"user": {"login": "author"}}, rules, ["flashinfer/api.py"]
            ),
            ["admin", "maintainer"],
        )

    def test_owner_lookup_failure_omits_unverified_owner(self):
        from pr_checks.api_gate import Context, Gate
        from pr_checks.github_api import GitHubError

        class API:
            def request(self, method, path):
                if "/unverified/" in path:
                    raise GitHubError(403, "Permission lookup denied")
                return {"role_name": "maintain", "user": {"type": "User"}}

        warnings = []
        gate = Gate(API(), Context("org/repo", "42", {}), warning=warnings.append)
        self.assertEqual(
            gate.maintainer_hints(
                {"user": {"login": "author"}},
                "* @unverified @verified",
                ["flashinfer/api.py"],
            ),
            ["verified"],
        )
        self.assertEqual(len(warnings), 1)
        self.assertIn("unverified", warnings[0])

    def test_owner_hints_do_not_claim_unrelated_permissions(self):
        from pr_checks.api_report import render_summary

        report = {
            "execution_status": "COMPLETE",
            "findings": [
                {
                    "api": "flashinfer.foo",
                    "path": "flashinfer/foo.py",
                    "line": 1,
                    "classification": "BREAKING",
                    "message": "Removed API",
                    "before": "def foo(x)",
                    "after": "",
                    "anchors": [],
                }
            ],
        }
        body = render_summary(
            report, repo="org/repo", head="a" * 40, maintainers=["owner", "org/team"]
        )
        self.assertIn("Code owners: @owner, @org/team", body)
        self.assertIn("non-author maintainer/admin", body)


class CompactReportTest(unittest.TestCase):
    def finding(self, before, after):
        from dataclasses import asdict

        return asdict(
            api_diff.classify_signature(api_function(before), api_function(after))
        )

    def test_moved_parameter_does_not_repeat_shifted_parameters(self):
        from pr_checks.api_report import render_inline

        args = ", ".join(f"p{i}: Tensor" for i in range(40))
        f = self.finding(
            f"def api(x, scale: Tensor, {args})",
            f"def api(x, {args}, scale: Tensor=None)",
        )
        body = render_inline(f)
        self.assertLess(len(body), 900)
        self.assertNotIn("p20", body)
        self.assertIn("scale=None", body)
        self.assertIn("became optional", body)
        self.assertIn("`scale` moved", body)
        self.assertEqual(body.count("Existing positional calls"), 1)
        self.assertNotIn("accepted calling convention", body)

    def test_separate_changes_and_return_annotation_are_preserved(self):
        from pr_checks.api_report import diff

        args = ", ".join(f"p{i}" for i in range(30))
        body = diff(
            self.finding(
                f"def api(x, {args}, z=0) -> Tensor",
                f"def api(x, added, {args}, z=1) -> Tuple[Tensor, Tensor]",
            )
        )
        for changed in ("added", "z=0", "z=1", "-> Tensor", "-> Tuple[Tensor, Tensor]"):
            self.assertIn(changed, body)
        self.assertNotIn("p15", body)

    def test_annotation_changes_and_nested_defaults_survive(self):
        from pr_checks.api_report import diff

        body = diff(
            self.finding(
                'def api(x: Tensor | None, cfg=(1, 2), mode="a,b")',
                'def api(x: Tensor, cfg=(1, 3), mode="a,c")',
            )
        )
        for changed in ("Tensor | None", "x: Tensor", "(1, 2)", "(1, 3)", "a,b", "a,c"):
            self.assertIn(changed, body)

    def test_removed_long_signature_only_needs_the_removed_api(self):
        from pr_checks.api_report import diff

        args = ", ".join(f"p{i}: Tensor" for i in range(40))
        body = diff({"before": f"def removed_api({args})", "after": "(removed)"})
        self.assertIn("removed_api(...)", body)
        self.assertNotIn("p20", body)

    def test_moved_positional_only_parameter_can_become_optional(self):
        from pr_checks.api_report import render_inline

        body = render_inline(
            self.finding("def api(scale, x, /)", "def api(x, scale=None, /)")
        )
        self.assertIn("became optional", body)

    def test_alias_only_changes_remain_visible(self):
        from pr_checks.api_report import diff

        body = diff(
            {
                "before": "def api(x: Alias)  # Alias = Tensor | None",
                "after": "def api(x: Alias)  # Alias = Tensor",
            }
        )
        self.assertIn("Alias = Tensor | None", body)
        self.assertIn("Alias = Tensor", body)

    def test_owners_are_limited_and_link_to_target_revision(self):
        from pr_checks.api_report import render_summary

        f = self.finding("def api(x, y)", "def api(x)")
        body = render_summary(
            {"execution_status": "COMPLETE", "base": "b" * 40, "findings": [f]},
            repo="org/repo",
            head="a" * 40,
            maintainers=["one", "two", "three", "four", "five"],
        )
        self.assertIn("@one, @two, @three", body)
        self.assertNotIn("@four", body)
        self.assertIn("+2 owners", body)
        self.assertIn("/blob/" + "b" * 40 + "/.github/CODEOWNERS", body)
        self.assertIn("API BREAK expected, reason: ...", body)

    def test_expected_reason_is_optional_but_must_be_nonempty_when_present(self):
        from pr_checks.api_gate import parse_command, can_approve

        for body in (
            "@flashinfer-bot API BREAK expected",
            "@flashinfer-bot API BREAK expected, reason: intentional cleanup",
            "@flashinfer-bot API BREAK expected, REASON: migration: v2",
        ):
            self.assertEqual(parse_command(body), "expected")
        for body in (
            "@flashinfer-bot API BREAK expected, reason:",
            "@flashinfer-bot API BREAK expected, reason:   ",
            "@flashinfer-bot API BREAK expected, reason: ok\nextra command",
            "@flashinfer-bot API BREAK expected please",
        ):
            self.assertIsNone(parse_command(body))
        self.assertEqual(parse_command("@flashinfer-bot API BREAK revoke"), "revoke")
        self.assertFalse(can_approve("admin", "author", "author", "User"))
        self.assertFalse(can_approve("write", "owner", "author", "User"))


class ApiGateWorkflowSplitTest(unittest.TestCase):
    """Gate workflow split, concurrency ordering, revoke, and push invalidation."""

    def _make_harness(self, *, head_sha: str, base_sha: str = "b" * 40):
        from pr_checks.api_gate import Context, Gate

        state = {
            "pr": {
                "number": 42,
                "state": "open",
                "user": {"login": "author"},
                "head": {"sha": head_sha},
                "base": {"ref": "main", "sha": base_sha},
            },
            "timeline": [],
            "statuses": [],
            "comments": {},
            "runs": {},
            "reactions": [],
            "roles": {"maintainer": ("maintain", "User"), "author": ("admin", "User")},
            "next_status_id": 100,
        }

        class FakeAPI:
            def request(self, method, path, data=None):
                if method == "GET" and path.endswith("/pulls/42"):
                    return {
                        **state["pr"],
                        "head": dict(state["pr"]["head"]),
                        "base": dict(state["pr"]["base"]),
                    }
                if method == "GET" and "/actions/runs/" in path:
                    return state["runs"][path.rsplit("/", 1)[-1]]
                if method == "GET" and "/collaborators/" in path:
                    login = path.split("/collaborators/", 1)[1].split("/", 1)[0]
                    role, kind = state["roles"][login]
                    return {"role_name": role, "user": {"login": login, "type": kind}}
                if method == "GET" and "/issues/comments/" in path:
                    return state["comments"][int(path.rsplit("/", 1)[-1])]
                if method == "POST" and "/statuses/" in path:
                    state["next_status_id"] += 1
                    record = {
                        "id": state["next_status_id"],
                        "sha": path.rsplit("/", 1)[-1],
                        "created_at": "2026-12-10T00:00:00Z",
                        "creator": {"login": "github-actions[bot]"},
                        **data,
                    }
                    state["statuses"].append(record)
                    return record
                if method == "POST" and "/reactions" in path:
                    cid = int(path.split("/issues/comments/", 1)[1].split("/", 1)[0])
                    state["reactions"].append((cid, data["content"]))
                    return {"content": data["content"]}
                raise AssertionError(f"Unexpected API call: {method} {path}")

            def paginate(self, path):
                if path.endswith("/timeline"):
                    return list(state["timeline"])
                if "/statuses" in path:
                    sha = path.split("/commits/", 1)[1].split("/", 1)[0]
                    return [s for s in state["statuses"] if s["sha"] == sha]
                if path.endswith("/pulls?state=open"):
                    return [state["pr"]]
                raise AssertionError(f"Unexpected paginate call: {path}")

        api = FakeAPI()

        def gate_for(run_id: str, event: str, workflow: str, payload: dict):
            state["runs"][run_id] = {
                "event": event,
                "path": f".github/workflows/{workflow}",
                "repository": {"full_name": "org/repo"},
            }
            gate = Gate(api, Context("org/repo", run_id, payload))
            gate.publish = lambda *args, **kwargs: {"posted": 0}
            return gate

        def run_scan(run_id: str, report: dict, expected_head: str) -> None:
            gate = gate_for(
                run_id, "workflow_run", "pr-api-compatibility-report.yml", {}
            )
            gate.scan = lambda pr: dict(report)
            gate.run_scan(42, expected_head=expected_head)

        def run_command(
            run_id: str, cid: int, body: str, ts: str, report: dict
        ) -> None:
            comment = {
                "id": cid,
                "body": body,
                "user": {"login": "maintainer", "type": "User"},
                "created_at": ts,
                "updated_at": ts,
                "html_url": f"https://github.com/org/repo/pull/42#issuecomment-{cid}",
            }
            state["comments"][cid] = comment
            gate = gate_for(
                run_id,
                "issue_comment",
                "ci-bot-commands.yml",
                {"action": "created", "issue": {"number": 42}, "comment": comment},
            )
            gate.handle_command(scan=lambda pr: dict(report))

        def latest_gate(sha: str | None = None) -> str:
            return [
                s
                for s in state["statuses"]
                if s["context"] == "API compatibility"
                and (sha is None or s["sha"] == sha)
            ][-1]["state"]

        return state, gate_for, run_scan, run_command, latest_gate

    def _breaking_report(self, head_sha: str, base_sha: str = "b" * 40) -> dict:
        return {
            "execution_status": "COMPLETE",
            "base": base_sha,
            "head": head_sha,
            "findings": [
                {
                    "check": "public_api_removed",
                    "path": "flashinfer/api.py",
                    "line": 1,
                    "message": "Removed",
                    "level": "error",
                    "classification": "BREAKING",
                    "api": "flashinfer.api.foo",
                    "before": "def foo()",
                    "after": "(removed)",
                    "anchors": [],
                }
            ],
        }

    def test_revoke_prevents_delayed_reporter_from_restoring_green(self) -> None:
        head = "a" * 40
        _, _, run_scan, run_command, latest_gate = self._make_harness(head_sha=head)
        report = self._breaking_report(head)

        run_scan("10", report, head)
        self.assertEqual(latest_gate(), "failure")

        run_command(
            "11",
            501,
            "@flashinfer-bot API BREAK expected, reason: planned migration",
            "2026-12-10T00:01:00Z",
            report,
        )
        self.assertEqual(latest_gate(), "success")

        run_command(
            "12",
            502,
            "@flashinfer-bot API BREAK revoke",
            "2026-12-10T00:02:00Z",
            report,
        )
        self.assertEqual(latest_gate(), "failure")

        # Delayed workflow_run reporter on the same head must stay failure.
        run_scan("13", report, head)
        self.assertEqual(latest_gate(), "failure")

    def test_new_commit_and_incomplete_scan_invalidate_old_approval(self) -> None:
        head1, head2 = "a" * 40, "c" * 40
        state, gate_for, run_scan, run_command, latest_gate = self._make_harness(
            head_sha=head1
        )
        report1 = self._breaking_report(head1)

        run_scan("20", report1, head1)
        run_command(
            "21",
            601,
            "@flashinfer-bot API BREAK expected",
            "2026-12-10T00:01:00Z",
            report1,
        )
        self.assertEqual(latest_gate(head1), "success")

        # Push head2: stale head1 reporter is ignored; old approval does not apply.
        state["pr"]["head"]["sha"] = head2
        stale = gate_for("22", "workflow_run", "pr-api-compatibility-report.yml", {})
        stale.scan = lambda pr: (_ for _ in ()).throw(AssertionError("stale head"))
        stale.run_scan(42, expected_head=head1)

        run_scan("23", self._breaking_report(head2), head2)
        self.assertEqual(latest_gate(head2), "failure")

        # Force-push back to head1: new generation invalidates old approval.
        state["pr"]["head"]["sha"] = head1
        state["timeline"].append({"event": "head_ref_force_pushed", "id": 999})
        run_scan("24", report1, head1)
        self.assertEqual(latest_gate(head1), "failure")

        # Incomplete scan never reuses a pass.
        run_scan(
            "25",
            {
                "execution_status": "FAILED",
                "base": "b" * 40,
                "head": head1,
                "findings": [],
                "error": "parse error",
            },
            head1,
        )
        self.assertEqual(latest_gate(head1), "error")

    def test_workflows_split_readonly_pr_and_shared_concurrency_queue(self) -> None:
        root = SCRIPTS_DIR.parents[1]
        pr_wf = (root / ".github/workflows/pr-api-compatibility.yml").read_text()
        report_wf = (
            root / ".github/workflows/pr-api-compatibility-report.yml"
        ).read_text()
        cmd_wf = (root / ".github/workflows/ci-bot-commands.yml").read_text()

        self.assertIn("pull_request:", pr_wf)
        self.assertNotIn("pull_request_target:", pr_wf)
        self.assertIn("permissions: {}", pr_wf)
        self.assertNotIn("actions/checkout@", pr_wf)
        self.assertNotIn("check_pr_api_diff.py", pr_wf)
        self.assertNotIn("statuses: write", pr_wf)
        self.assertNotIn("pull-requests: write", pr_wf)

        self.assertIn("workflow_run:", report_wf)
        self.assertIn("workflow_dispatch:", report_wf)
        self.assertIn('workflows: ["PR API Compatibility"]', report_wf)
        self.assertIn("ref: ${{ github.event.repository.default_branch }}", report_wf)
        self.assertIn("api_gate.py scan", report_wf)
        self.assertIn(
            "group: api-compatibility-${{ github.repository }}-${{ needs.resolve-pr.outputs.pr_number }}",
            report_wf,
        )
        self.assertIn("queue: max", report_wf)
        self.assertIn("conclusion != 'cancelled'", report_wf)
        self.assertIn(
            "(failure() || cancelled()) && steps.scan.outcome != 'success'",
            report_wf,
        )
        self.assertIn(
            "listPullRequestsAssociatedWithCommit({\n                owner,\n                repo,",
            report_wf,
        )
        self.assertNotIn("owner: headOwner", report_wf)
        self.assertIn(
            "group: api-compatibility-${{ github.repository }}-${{ github.event.issue.number }}",
            cmd_wf,
        )
        self.assertNotIn("actions/checkout@v4", cmd_wf)
        self.assertIn(
            "contains(github.event.changes.body.from, '@flashinfer-bot')", cmd_wf
        )
        self.assertNotIn("github.event.action != 'created' ||", cmd_wf)

    def test_base_advance_during_scan_retries_once_and_never_stays_pending(
        self,
    ) -> None:
        head = "a" * 40
        state, gate_for, _, _, latest_gate = self._make_harness(head_sha=head)

        # Case 1: main moves once during scan -> retry succeeds and publishes terminal status.
        calls = {"count": 0}

        def scan_moving_base_once(pr: dict) -> dict:
            calls["count"] += 1
            if calls["count"] == 1:
                state["pr"]["base"]["sha"] = "d" * 40
            return {
                "execution_status": "COMPLETE",
                "base": pr["base"]["sha"],
                "head": head,
                "findings": [],
            }

        gate = gate_for("30", "workflow_run", "pr-api-compatibility-report.yml", {})
        gate.scan = scan_moving_base_once
        gate.run_scan(42, expected_head=head)
        self.assertEqual(calls["count"], 2)
        self.assertEqual(latest_gate(head), "success")

        # Case 2: main moves on both attempts -> writes error instead of staying pending.
        calls["count"] = 0

        def scan_moving_base_always(pr: dict) -> dict:
            calls["count"] += 1
            state["pr"]["base"]["sha"] = f"{calls['count']:040x}"
            return {
                "execution_status": "COMPLETE",
                "base": pr["base"]["sha"],
                "head": head,
                "findings": [],
            }

        gate2 = gate_for("31", "workflow_run", "pr-api-compatibility-report.yml", {})
        gate2.scan = scan_moving_base_always
        gate2.run_scan(42, expected_head=head)
        self.assertEqual(calls["count"], 2)
        self.assertEqual(latest_gate(head), "error")

        # Case 3: scan raises after main moved -> still publishes error on the active head.
        def scan_raises_after_base_move(pr: dict) -> dict:
            state["pr"]["base"]["sha"] = "e" * 40
            raise RuntimeError("git fetch failed")

        gate3 = gate_for("32", "workflow_run", "pr-api-compatibility-report.yml", {})
        gate3.scan = scan_raises_after_base_move
        with self.assertRaises(RuntimeError):
            gate3.run_scan(42, expected_head=head)
        self.assertEqual(latest_gate(head), "error")

    def test_command_scan_base_advance_writes_error_and_ignores_non_main(self) -> None:
        head = "a" * 40
        state, gate_for, run_scan, _, latest_gate = self._make_harness(head_sha=head)
        report = self._breaking_report(head)
        run_scan("40", report, head)
        self.assertEqual(latest_gate(head), "failure")

        # Main advances during command_scan -> must write error, never stay pending.
        comment = {
            "id": 701,
            "body": "@flashinfer-bot API BREAK expected",
            "user": {"login": "maintainer", "type": "User"},
            "created_at": "2026-12-10T00:05:00Z",
            "updated_at": "2026-12-10T00:05:00Z",
            "html_url": "https://github.com/org/repo/pull/42#issuecomment-701",
        }
        state["comments"][701] = comment
        gate = gate_for(
            "41",
            "issue_comment",
            "ci-bot-commands.yml",
            {"action": "created", "issue": {"number": 42}, "comment": comment},
        )

        def scan_moving_base(pr: dict) -> dict:
            state["pr"]["base"]["sha"] = "f" * 40
            return dict(report)

        gate.handle_command(scan=scan_moving_base)
        self.assertEqual(latest_gate(head), "error")

        # Non-main PRs must be ignored by handle_command and changed_approval.
        state["pr"]["base"]["ref"] = "release"
        before = len(state["statuses"])
        gate_non_main = gate_for(
            "42",
            "issue_comment",
            "ci-bot-commands.yml",
            {
                "action": "created",
                "issue": {"number": 42},
                "comment": {
                    **comment,
                    "id": 702,
                    "body": "@flashinfer-bot API BREAK revoke",
                },
            },
        )
        gate_non_main.handle_command(
            scan=lambda pr: (_ for _ in ()).throw(AssertionError("non-main PR"))
        )
        self.assertEqual(len(state["statuses"]), before)

    def test_checkout_failure_overwrites_existing_success_on_same_sha(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        report_wf = (
            SCRIPTS_DIR.parents[1] / ".github/workflows/pr-api-compatibility-report.yml"
        ).read_text()
        pending_pos = report_wf.index("Mark current API gate pending")
        checkout_pos = report_wf.index("actions/checkout@")
        fallback_pos = report_wf.index("Fail API gate if workflow execution failed")
        self.assertLess(pending_pos, checkout_pos)
        self.assertIn("run: &api-gate-status |", report_wf[pending_pos:checkout_pos])
        self.assertIn("run: *api-gate-status", report_wf[fallback_pos:])
        self.assertNotIn("api_gate.py", report_wf[pending_pos:checkout_pos])
        self.assertNotIn("api_gate.py", report_wf[fallback_pos:])

        match = re.search(
            r"python3 - <<'PYTHON'\n(.*?)\n[ \t]+PYTHON",
            report_wf[pending_pos:checkout_pos],
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        inline_script = textwrap.dedent(match.group(1))

        head_sha = "a" * 40
        pr_state = {
            "number": 42,
            "state": "open",
            "head": {"sha": head_sha},
            "base": {"ref": "main", "sha": "b" * 40},
        }
        statuses = [
            {"sha": head_sha, "context": "API compatibility", "state": "success"},
            {"sha": head_sha, "context": "api-scan/pr-42", "state": "success"},
        ]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _send(self, code, payload):
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/repos/org/repo/pulls/42":
                    self._send(200, pr_state)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == f"/repos/org/repo/statuses/{head_sha}":
                    payload = json.loads(
                        self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    )
                    statuses.append({"sha": head_sha, **payload})
                    self._send(201, payload)
                else:
                    self.send_response(404)
                    self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as empty_dir:
                base_env = {
                    k: v
                    for k, v in os.environ.items()
                    if k.lower()
                    not in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
                }
                base_env.update(
                    {
                        "NO_PROXY": "127.0.0.1,localhost",
                        "GH_TOKEN": "test-token",
                        "GITHUB_API_URL": f"http://127.0.0.1:{server.server_address[1]}",
                        "GITHUB_SERVER_URL": "https://github.com",
                        "GITHUB_REPOSITORY": "org/repo",
                        "GITHUB_RUN_ID": "777",
                        "PR_NUMBER": "42",
                        "HEAD_SHA": head_sha,
                    }
                )

                def run_inline(state_val: str, desc: str) -> None:
                    subprocess.run(
                        [sys.executable, "-c", inline_script],
                        cwd=empty_dir,
                        env={
                            **base_env,
                            "API_GATE_STATE": state_val,
                            "API_GATE_DESCRIPTION": desc,
                        },
                        capture_output=True,
                        text=True,
                        check=True,
                    )

                def latest_pair() -> tuple[str, str]:
                    return (
                        [s for s in statuses if s["context"] == "API compatibility"][
                            -1
                        ]["state"],
                        [s for s in statuses if s["context"] == "api-scan/pr-42"][-1][
                            "state"
                        ],
                    )

                # Pre-checkout pending clears old success; checkout failure writes error.
                run_inline("pending", "Preparing trusted API scan")
                self.assertEqual(latest_pair(), ("pending", "pending"))

                run_inline("error", "Trusted API workflow did not complete")
                self.assertEqual(latest_pair(), ("error", "error"))

                # Even without prior pending, error fallback overwrites stale success.
                statuses.append(
                    {
                        "sha": head_sha,
                        "context": "API compatibility",
                        "state": "success",
                    }
                )
                run_inline("error", "Trusted API workflow did not complete")
                self.assertEqual(latest_pair(), ("error", "error"))

                # Guards: moved head or non-main base must not overwrite statuses.
                before = len(statuses)
                pr_state["head"]["sha"] = "c" * 40
                run_inline("error", "Trusted API workflow did not complete")
                pr_state["head"]["sha"] = head_sha
                pr_state["base"]["ref"] = "release"
                run_inline("error", "Trusted API workflow did not complete")
                self.assertEqual(len(statuses), before)

                # workflow_dispatch has empty HEAD_SHA and targets the PR's current head.
                pr_state["base"]["ref"] = "main"
                base_env["HEAD_SHA"] = ""
                run_inline("pending", "Preparing trusted API scan")
                self.assertEqual(latest_pair(), ("pending", "pending"))
        finally:
            server.shutdown()
            server.server_close()

    def test_evaluate_safely_base_advance_and_provenance_transitions(self) -> None:
        head = "a" * 40
        state, gate_for, _, run_command, latest_gate = self._make_harness(head_sha=head)
        report = self._breaking_report(head)

        # 1. evaluate_safely writes error even if main advances before the exception handler runs.
        gate = gate_for("50", "workflow_run", "pr-api-compatibility-report.yml", {})
        pr = gate.bind(gate.pull(42))

        def failing_evaluate(p: dict, r: dict) -> bool:
            state["pr"]["base"]["sha"] = "d" * 40
            raise RuntimeError("transient github 502")

        gate.evaluate = failing_evaluate
        self.assertFalse(gate.evaluate_safely(pr, report))
        self.assertEqual(latest_gate(head), "error")

        # 2. workflow_dispatch and legacy pull_request_target scans satisfy trusted_scan.
        for run_id, base_sha, event, workflow, comment_id in (
            (
                "51",
                "b" * 40,
                "workflow_dispatch",
                "pr-api-compatibility-report.yml",
                801,
            ),
            ("52", "f" * 40, "pull_request_target", "pr-api-compatibility.yml", 802),
        ):
            state["pr"]["base"]["sha"] = base_sha
            scan_gate = gate_for(run_id, event, workflow, {})
            scan_gate.scan = lambda p, rep=report: dict(rep)
            scan_gate.run_scan(42, expected_head=head)
            self.assertEqual(latest_gate(head), "failure")
            run_command(
                f"{run_id}1",
                comment_id,
                "@flashinfer-bot API BREAK expected",
                "2026-12-10T00:05:00Z",
                report,
            )
            self.assertEqual(latest_gate(head), "success")

        # 3. Stale approval after main advances warns and reacts confused with rerun guidance.
        state["pr"]["base"]["sha"] = "e" * 40
        warnings: list[str] = []
        comment = {
            "id": 803,
            "body": "@flashinfer-bot API BREAK expected",
            "user": {"login": "maintainer", "type": "User"},
            "created_at": "2026-12-10T00:06:00Z",
            "updated_at": "2026-12-10T00:06:00Z",
            "html_url": "https://github.com/org/repo/pull/42#issuecomment-803",
        }
        state["comments"][803] = comment
        cmd_gate = gate_for(
            "53",
            "issue_comment",
            "ci-bot-commands.yml",
            {"action": "created", "issue": {"number": 42}, "comment": comment},
        )
        cmd_gate.warning = warnings.append
        cmd_gate.handle_command(
            scan=lambda p: (_ for _ in ()).throw(AssertionError("should not rescan"))
        )
        self.assertTrue(any("workflow_dispatch" in w for w in warnings), warnings)
        self.assertIn((803, "confused"), state["reactions"])


if __name__ == "__main__":
    unittest.main()
