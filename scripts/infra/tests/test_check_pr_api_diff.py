from __future__ import annotations

import io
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
from dataclasses import asdict
from pathlib import Path
from typing import Iterator
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import check_pr_api_diff as api_diff  # noqa: E402
from pr_checks import git_compare  # noqa: E402


def api_function(signature: str) -> api_diff.ApiFunction:
    source = f"@flashinfer_api\n{signature}:\n    pass\n"
    return api_diff.extract_public_apis("flashinfer/example.py", source)["api"]


def class_source(name: str, signature: str) -> str:
    return f"class {name}:\n    @flashinfer_api\n    {signature}:\n        pass\n"


def run_git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=repo, text=True, stderr=subprocess.DEVNULL
    ).strip()


def commit_snapshot(repo: Path, files: dict[str, str], message: str) -> str:
    for child in repo.iterdir():
        if child.name != ".git":
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    for rel, source in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "-m", message)
    return run_git(repo, "rev-parse", "HEAD")


@contextmanager
def working_directory(path: Path) -> Iterator[None]:
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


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
            src = "@flashinfer_api\ndef api(*, mode: str = 'old') -> None:\n    pass\n"
            files = {"flashinfer/main_api.py": src, "flashinfer/pr_api.py": src}
            if add_undocumented_apis:
                files["docs/api/example.rst"] = (
                    ".. currentmodule:: flashinfer.main_api\n\n.. autofunction:: api\n\n"
                    ".. currentmodule:: flashinfer.pr_api\n\n.. autofunction:: api\n"
                )
            stale_base = commit_snapshot(repo, files, "initial main")
            run_git(repo, "checkout", "-q", "-b", "pr")
            pr_files = {**files, "packaging.txt": "PR packaging fix\n"}
            if change_pr_api:
                pr_files["flashinfer/pr_api.py"] = src.replace("'old'", "'new'")
                if add_undocumented_apis:
                    pr_files["flashinfer/pr_api.py"] += (
                        '\n@flashinfer_api\ndef pr_added() -> None:\n    """Run."""\n    pass\n'
                    )
            commit_snapshot(repo, pr_files, "PR changes")
            run_git(repo, "checkout", "-q", "main")
            main_files = {
                **files,
                "flashinfer/main_api.py": src.replace("'old'", "'new'"),
            }
            if add_undocumented_apis:
                main_files["flashinfer/main_api.py"] += (
                    '\n@flashinfer_api\ndef main_added() -> None:\n    """Run."""\n    pass\n'
                )
            target = commit_snapshot(repo, main_files, "unrelated main API change")
            run_git(repo, "checkout", "-q", "pr")
            if sync_main:
                run_git(repo, "merge", "--no-ff", "main", "-m", "sync main")
            pr_head = run_git(repo, "rev-parse", "HEAD")
            run_git(repo, "checkout", "-q", "main")
            run_git(repo, "merge", "--no-ff", "pr", "-m", "PR test merge")
            yield repo, stale_base, target, pr_head, run_git(repo, "rev-parse", "HEAD")

    def test_main_sync_and_own_changes_and_invalid_merge(self) -> None:
        with self.repository(sync_main=True, change_pr_api=False) as snap:
            repo, stale_base, target, pr_head, merge = snap
            with working_directory(repo):
                self.assertEqual(len(api_diff.check(stale_base, pr_head)), 1)
                base, head = git_compare.resolve_pr_comparison(merge, pr_head)
                self.assertEqual((base, head), (target, pr_head))
                self.assertEqual(api_diff.check(base, head), [])
                with self.assertRaisesRegex(RuntimeError, "two-parent PR test merge"):
                    git_compare.resolve_pr_comparison(target, pr_head)
                with self.assertRaisesRegex(RuntimeError, "expected head"):
                    git_compare.resolve_pr_comparison(merge, stale_base)
            out = repo / "github-output"
            res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "pr_checks/git_compare.py"),
                    "--head",
                    pr_head,
                    "--github-output",
                    str(out),
                ],
                cwd=repo,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(out.read_text(), f"base={target}\nhead={pr_head}\n")
            self.assertNotIn(stale_base, res.stdout)

        for sync_main in (False, True):
            with self.repository(sync_main=sync_main, change_pr_api=True) as snap:
                repo, _, _, pr_head, merge = snap
                with working_directory(repo):
                    base, head = git_compare.resolve_pr_comparison(merge, pr_head)
                    findings = api_diff.check(base, head)
                self.assertEqual(
                    [(f.check, f.path) for f in findings],
                    [("public_api_signature_changed", "flashinfer/pr_api.py")],
                )

    def test_static_documentation_filters_synced_main_findings(self) -> None:
        for change_pr_api in (False, True):
            with self.repository(
                sync_main=True, change_pr_api=change_pr_api, add_undocumented_apis=True
            ) as snap:
                repo, stale_base, target, pr_head, merge = snap
                with working_directory(repo):
                    base, head = git_compare.resolve_pr_comparison(merge, pr_head)
                reports = {}
                for label, cmp_base in (("stale", stale_base), ("aligned", base)):
                    rep = repo / f"{label}.json"
                    subprocess.run(
                        [
                            sys.executable,
                            str(SCRIPTS_DIR / "check_pr_document.py"),
                            "--base",
                            cmp_base,
                            "--head",
                            head,
                            "--report-json",
                            str(rep),
                        ],
                        cwd=repo,
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    reports[label] = json.loads(rep.read_text())
                self.assertIn(
                    "flashinfer.main_api.main_added is absent from docs/api/*.rst",
                    [f["message"] for f in reports["stale"]["findings"]],
                )
                aligned = reports["aligned"]
                self.assertEqual((aligned["base"], aligned["head"]), (target, pr_head))
                expected = (
                    ["flashinfer.pr_api.pr_added is absent from docs/api/*.rst"]
                    if change_pr_api
                    else []
                )
                self.assertEqual([f["message"] for f in aligned["findings"]], expected)

    def test_trusted_scan_git_objects_and_invalid_merge_rejection(self) -> None:
        from pr_checks.api_gate import Context, Gate

        for sync_main, change_pr_api in ((False, True), (True, False), (True, True)):
            with self.repository(
                sync_main=sync_main, change_pr_api=change_pr_api
            ) as snap:
                repo, stale_base, target, pr_head, merge = snap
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

        for missing in (False, True):
            with self.repository(sync_main=True, change_pr_api=False) as snap:
                repo, stale_base, target, pr_head, merge = snap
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
                err = subprocess.CalledProcessError if missing else RuntimeError
                with (
                    working_directory(repo),
                    mock.patch("pr_checks.api_gate.time.sleep"),
                    self.assertRaises(err),
                ):
                    gate.scan(pr)
                self.assertFalse((repo / "reports/public-api.json").exists())

        # Fallback to refs/pull/N/head when refs/pull/N/merge is absent; reject head mismatch; retry GET only.
        from urllib.error import HTTPError
        from pr_checks.github_api import GitHub, GitHubError

        with self.repository(sync_main=True, change_pr_api=True) as snap:
            repo, stale_base, target, pr_head, _ = snap
            run_git(repo, "remote", "add", "origin", str(repo))
            run_git(repo, "update-ref", "refs/pull/3/head", pr_head)
            run_git(repo, "checkout", "-q", "--detach", target)
            api = mock.Mock()
            api.request.return_value = {"object": {"sha": target}}
            gate = Gate(api, Context("org/repo", "1", {}))
            pr = {"number": 3, "base": {"sha": stale_base}, "head": {"sha": pr_head}}
            real_run = subprocess.run
            fetch_calls = {"merge": 0, "head": 0}

            def flaky_run(cmd, *args, **kwargs):
                if cmd[:2] == ["git", "fetch"]:
                    if "refs/pull/3/merge" in cmd:
                        fetch_calls["merge"] += 1
                        raise subprocess.TimeoutExpired(cmd, 180)
                    if "refs/pull/3/head" in cmd:
                        fetch_calls["head"] += 1
                        if fetch_calls["head"] == 1:
                            raise subprocess.TimeoutExpired(cmd, 180)
                return real_run(cmd, *args, **kwargs)

            with working_directory(repo), mock.patch("pr_checks.api_gate.time.sleep"):
                with mock.patch("pr_checks.api_gate.subprocess.run", flaky_run):
                    report = gate.scan(pr)
                self.assertEqual(fetch_calls, {"merge": 2, "head": 2})
                self.assertEqual(
                    [f["path"] for f in report["findings"]], ["flashinfer/pr_api.py"]
                )
                with self.assertRaisesRegex(RuntimeError, "expected"):
                    gate.scan({**pr, "head": {"sha": stale_base}})
                # Live main lookup failure must fail closed rather than falling back to stale_base.
                api.request.side_effect = GitHubError(503, "down")
                with self.assertRaisesRegex(RuntimeError, "live main ref"):
                    gate.scan(pr)
                api.request.side_effect = None
                api.request.return_value = {"object": {"sha": ""}}
                with self.assertRaisesRegex(RuntimeError, "invalid commit SHA"):
                    gate.scan(pr)

        gh = GitHub("tok", "https://api.example")
        gh.opener = mock.Mock()
        gh.opener.open.side_effect = [
            HTTPError(
                "https://api.example/x", 502, "Bad Gateway", {}, io.BytesIO(b"{}")
            ),
            io.BytesIO(b'{"ok": true}'),
        ]
        with mock.patch("pr_checks.github_api.time.sleep"):
            self.assertEqual(gh.request("GET", "x"), {"ok": True})
            for err in (
                HTTPError(
                    "https://api.example/c", 502, "Bad Gateway", {}, io.BytesIO(b"{}")
                ),
                TimeoutError("read timed out"),
            ):
                gh.opener.open.reset_mock(side_effect=True)
                gh.opener.open.side_effect = err
                with self.assertRaises(GitHubError):
                    gh.request(
                        "POST", "repos/org/repo/issues/1/comments", {"body": "hi"}
                    )
                self.assertEqual(gh.opener.open.call_count, 1)


class SignatureAndAliasTest(unittest.TestCase):
    def test_compatible_and_breaking_signatures(self) -> None:
        fn = lambda s: api_function(s if "->" in s else f"{s} -> None")
        compatible = (
            ("def api(v: int, /)", "def api(v: int)"),
            ("def api(v: int) -> int", "def api(v: int) -> int | str"),
            (
                "def api(v: int) -> tuple[int, str]",
                "def api(v: int, alt=False) -> tuple[int, Optional[str]]",
            ),
            (
                "def api(v: int) -> tuple[int, int]",
                "def api(v: int, x=False) -> tuple[int, ...]",
            ),
            ("def api(v: int, *, a=1, b=2)", "def api(v: int, *, b=2, mid='x', a=1)"),
            ("def api(a: int, b: str)", "def api(a: int = 1, b: str = 'x')"),
            ("def api(v: Tensor)", "def api(v: typing.Optional[Tensor] = None)"),
            ("def api(v: Tensor)", "def api(v: Union[Tensor, None] = None)"),
            ("def api(v: Tensor)", "def api(v: Tensor | None = None)"),
            (
                "def api(b: Literal['a', 'b'] = 'a')",
                "def api(b: typing.Literal['c', 'b', 'a'] = 'a')",
            ),
            ("def api(v: int, *a, z=2)", "def api(v: int, *a, mid='x', z=2)"),
            ("def api(v: tuple[int, ...])", "def api(v: tuple[int | str, ...])"),
        )
        breaking = (
            ("def api(a: int, b: str)", "def api(a: int)"),
            ("def api(a: int, b: str)", "def api(x: int, b: str)"),
            ("def api(a: int, b: str)", "def api(b: str, a: int)"),
            ("def api(a: int, b: str)", "def api(a: int, mid=False, b: str = 'x')"),
            ("def api(b: Literal['a', 'b'] = 'a')", "def api(b: Literal['a'] = 'a')"),
            (
                "def api(b: Literal['a', 'b'] = 'a')",
                "def api(b: Literal['a', 'c'] = 'a')",
            ),
            ("def api(b: Literal['a', 'b'] = 'a')", "def api(b: str = 'a')"),
            ("def api(v: int = 1)", "def api(v: int = 2)"),
            ("def api(v: Optional[int] = None)", "def api(v: int = 0)"),
            ("def api(v: Tensor)", "def api(v: custom.Optional[Tensor] = None)"),
            ("def api(v: int)", "def api(v: int, *, req: str)"),
            ("def api(v: int, *a)", "def api(v: int, x='x', *a)"),
            ("def api(v: int, **kw)", "def api(v: int, *, x='x', **kw)"),
            ("def api(v: int) -> int | str", "def api(v: int) -> int"),
            ("def api(v: int)", "async def api(v: int)"),
        )
        for before, after in compatible:
            self.assertTrue(api_diff.is_compatible_api(fn(before), fn(after)), after)
        for before, after in breaking:
            self.assertFalse(api_diff.is_compatible_api(fn(before), fn(after)), after)

    def test_module_local_type_aliases(self) -> None:
        base_lit = '@flashinfer_api\ndef api(b: Literal["a", "b"] = "a") -> OldPlan:\n    pass\n'
        for before, after, expected in (
            (
                base_lit,
                'B = Literal["a", "b", "c"]\n@flashinfer_api\ndef api(b: B = "a") -> OldPlan:\n    pass\n',
                (),
            ),
            (
                base_lit,
                'B = Literal["a"]\n@flashinfer_api\ndef api(b: B = "a") -> OldPlan:\n    pass\n',
                ("public_api_signature_changed",),
            ),
            (
                "@flashinfer_api\ndef api(v: int) -> OldPlan:\n    pass\n",
                "P = Union[OldPlan, NewPlan]\n@flashinfer_api\ndef api(v: int, fb=False) -> P:\n    pass\n",
                (),
            ),
        ):
            findings = compare_snapshots(
                {"flashinfer/example.py": before}, {"flashinfer/example.py": after}
            )
            self.assertEqual(tuple(f.check for f in findings), expected)


class ReexportAndLazyExportTest(unittest.TestCase):
    def test_class_and_function_reexports(self) -> None:
        base = {
            "flashinfer/public.py": class_source(
                "Exported",
                "def member(self, value: Tensor, *, mode: str = 'fast') -> None",
            )
        }
        compat = class_source(
            "Target",
            "def member(self, value: Optional[Tensor] = None, *, mode: str = 'fast', meta: object = None) -> None",
        )
        cases = (
            (
                "from flashinfer.impl import Target as Exported\n",
                {"flashinfer/impl.py": compat},
                (),
            ),
            (
                "if runtime_cond:\n    from flashinfer.impl import Target as Exported\n",
                {"flashinfer/impl.py": compat},
                (),
            ),
            (
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from flashinfer.impl import Target as Exported\n",
                {"flashinfer/impl.py": compat},
                ("public_api_removed",),
            ),
            (
                'if __name__ == "__main__":\n    from flashinfer.impl import Target as Exported\n',
                {"flashinfer/impl.py": compat},
                ("public_api_removed",),
            ),
            (
                "from flashinfer.a import Target as Exported\nfrom flashinfer.b import Target as Exported\n",
                {"flashinfer/a.py": compat, "flashinfer/b.py": compat},
                ("public_api_removed",),
            ),
            (
                "from flashinfer.impl import Target as Exported\n",
                {
                    "flashinfer/impl.py": class_source(
                        "Target",
                        "def member(self, renamed: Tensor, *, mode: str = 'fast') -> None",
                    )
                },
                ("public_api_signature_changed",),
            ),
            (
                "from flashinfer.impl import Target as Exported\n",
                {"flashinfer/impl.py": "class Target:\n    pass\n"},
                ("public_api_removed",),
            ),
        )
        for pub, extra, expected in cases:
            findings = compare_snapshots(base, {"flashinfer/public.py": pub, **extra})
            self.assertEqual(tuple(f.check for f in findings), expected)

        # Function re-export
        fn = "@flashinfer_api\ndef {name}(v: int) -> None:\n    pass\n"
        self.assertEqual(
            compare_snapshots(
                {"flashinfer/public.py": fn.format(name="exported")},
                {
                    "flashinfer/public.py": "from flashinfer.impl import target as exported\n",
                    "flashinfer/impl.py": fn.format(name="target"),
                },
            ),
            [],
        )

    def test_lazy_export_table(self) -> None:
        lazy = (
            "_LAZY_EXPORTS = {\n"
            '    **{n: (".runtime", n) for n in sorted(_RUNTIME_NAMES)},\n'
            '    "facade": (".facade", None),\n'
            '    "api": (".impl", "api"),\n'
            '    "renamed": ("flashinfer.impl", "api"),\n'
            '    "outside": ("torch", "api"),\n'
            "}\n"
        )
        self.assertEqual(
            api_diff.exported_names(lazy),
            {
                "facade": "flashinfer",
                "api": "flashinfer.impl",
                "renamed": "flashinfer.impl",
            },
        )
        self.assertEqual(
            api_diff.exported_names(
                '_LAZY_EXPORTS = {"a": (".impl", "api"), "m": (".", None), "up": ("..x", None)}'
            ),
            api_diff.exported_names(
                '_LAZY_EXPORTS = {"a": ("flashinfer.impl", "api"), "m": ("flashinfer", None)}'
            ),
        )
        impl = "@flashinfer_api\ndef api(v: int) -> None:\n    pass\n"
        eager = {
            "flashinfer/__init__.py": "from . import facade\nfrom .impl import api\n",
            "flashinfer/impl.py": impl,
            "flashinfer/facade.py": "",
        }
        self.assertEqual(
            compare_snapshots(eager, {**eager, "flashinfer/__init__.py": lazy}), []
        )
        dropped = lazy.replace('    "facade": (".facade", None),\n', "")
        findings = compare_snapshots(
            {"flashinfer/__init__.py": lazy, "flashinfer/facade.py": ""},
            {"flashinfer/__init__.py": dropped, "flashinfer/facade.py": ""},
        )
        self.assertIn("public_export_removed", [f.check for f in findings])


class ExperimentalExclusionTest(unittest.TestCase):
    stable = "@flashinfer_api\ndef api(v: int) -> None:\n    pass\n"
    breaking = "@flashinfer_api\ndef api(renamed: int) -> None:\n    pass\n"
    exp_dec = "@flashinfer_experimental_api\ndef api(v: int) -> None:\n    pass\n"

    def test_experimental_surface_rules(self) -> None:
        exp_path = "flashinfer/experimental/feature/backend.py"
        core = "flashinfer/core.py"
        # Ignored: break/delete/add inside experimental, @flashinfer_experimental_api, graduation.
        for base, head in (
            ({exp_path: self.stable}, {exp_path: self.breaking}),
            ({core: self.stable, exp_path: self.stable}, {core: self.stable}),
            ({core: self.stable}, {core: self.stable, exp_path: self.stable}),
            ({core: self.exp_dec}, {core: self.exp_dec.replace("v:", "x:")}),
            ({exp_path: self.stable}, {core: self.stable}),
        ):
            self.assertEqual(compare_snapshots(base, head), [])

        # Reported: moving or re-exporting a stable API into experimental.
        self.assertEqual(
            tuple(
                f.check
                for f in compare_snapshots({core: self.stable}, {exp_path: self.stable})
            ),
            ("public_api_removed", "public_module_moved"),
        )
        self.assertEqual(
            tuple(
                f.check
                for f in compare_snapshots(
                    {core: self.stable},
                    {
                        core: "from flashinfer.experimental.feature import api\n",
                        "flashinfer/experimental/feature.py": self.stable,
                    },
                )
            ),
            ("public_api_removed",),
        )

    @unittest.skipUnless(shutil.which("rg"), "list_apis.sh requires ripgrep")
    def test_list_apis_excludes_experimental_unless_requested(self) -> None:
        script = SCRIPTS_DIR.parent / "list_apis.sh"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel, src in (
                (
                    "flashinfer/core.py",
                    "@flashinfer_api\ndef stable_api(v: int) -> None:\n    pass\n"
                    "@flashinfer_experimental_api\ndef exp_api(v: int) -> None:\n    pass\n",
                ),
                (
                    "flashinfer/experimental/f/b.py",
                    "@flashinfer_api\ndef backend_entry(v: int) -> None:\n    pass\n",
                ),
            ):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(src)
            default = subprocess.check_output(
                ["bash", str(script), "-d", "-p", "flashinfer/"], cwd=root, text=True
            )
            self.assertIn("def stable_api(", default)
            self.assertNotIn("def exp_api(", default)
            self.assertNotIn("def backend_entry(", default)
            included = subprocess.check_output(
                ["bash", str(script), "-d", "-p", "-x", "flashinfer/"],
                cwd=root,
                text=True,
            )
            for name in ("stable_api", "exp_api", "backend_entry"):
                self.assertIn(f"def {name}(", included)


class CodeOwnersAndReportTest(unittest.TestCase):
    def test_codeowners_matching_and_maintainer_verification(self) -> None:
        from pr_checks.api_codeowners import owners_for_paths
        from pr_checks.api_gate import Context, Gate
        from pr_checks.github_api import GitHubError

        rules = (
            "* @global @flashinfer-bot\n"
            "/flashinfer/ @core\n"
            "/flashinfer/sampling.py @sampling @org/team # comment\n"
            "/docs/* @docs\n"
            "apps/ @apps\n"
            "/apps/private\n"
            "*.cu @cuda\n"
        )
        for path, owners in (
            ("README.md", ["global"]),
            ("flashinfer/sampling.py", ["sampling", "org/team"]),
            ("flashinfer/sub/api.py", ["core"]),
            ("docs/nested/start.md", ["global"]),
            ("apps/private/api.py", []),
            ("csrc/kernel.cu", ["cuda"]),
        ):
            self.assertEqual(owners_for_paths(rules, [path]), owners)

        roles = {
            "admin": ("admin", "User"),
            "maintainer": ("maintain", "User"),
            "writer": ("write", "User"),
            "bot": ("admin", "Bot"),
        }
        warnings: list[str] = []

        class API:
            def request(self, method, path):
                name = path.split("/")[-2]
                if name == "unverified":
                    raise GitHubError(403, "denied")
                role, kind = roles.get(name, (None, "User"))
                return {
                    "role_name": role,
                    "permission": "write",
                    "user": {"login": name, "type": kind},
                }

        gate = Gate(API(), Context("org/repo", "42", {}), warning=warnings.append)
        self.assertEqual(
            gate.maintainer_hints(
                {"user": {"login": "author"}},
                "* @writer @admin @maintainer @bot @unverified @AUTHOR @org/team",
                ["flashinfer/api.py"],
            ),
            ["admin", "maintainer"],
        )
        self.assertEqual(len(warnings), 1)

    def test_compact_report_and_command_parsing(self) -> None:
        from pr_checks.api_gate import can_approve, parse_command
        from pr_checks.api_report import diff, render_inline, render_summary

        finding = lambda b, a: asdict(
            api_diff.classify_signature(api_function(b), api_function(a))
        )
        args = ", ".join(f"p{i}: Tensor" for i in range(40))
        inline = render_inline(
            finding(
                f"def api(x, scale: Tensor, {args})",
                f"def api(x, {args}, scale: Tensor=None)",
            )
        )
        self.assertLess(len(inline), 900)
        self.assertNotIn("p20", inline)
        self.assertIn("became optional", inline)
        self.assertIn("`scale` moved", inline)

        d = diff(
            finding(
                f"def api(x, {args}, z=0) -> Tensor",
                f"def api(x, added, {args}, z=1) -> Tuple[Tensor, Tensor]",
            )
        )
        for token in ("added", "z=0", "z=1", "-> Tuple[Tensor, Tensor]"):
            self.assertIn(token, d)
        self.assertNotIn("p15", d)
        self.assertIn(
            "removed_api(...)",
            diff({"before": f"def removed_api({args})", "after": "(removed)"}),
        )
        self.assertIn(
            "Alias = Tensor",
            diff(
                {
                    "before": "def api(x: Alias)  # Alias = Tensor | None",
                    "after": "def api(x: Alias)  # Alias = Tensor",
                }
            ),
        )

        summary = render_summary(
            {
                "execution_status": "COMPLETE",
                "base": "b" * 40,
                "findings": [finding("def api(x, y)", "def api(x)")],
            },
            repo="org/repo",
            head="a" * 40,
            maintainers=["one", "two", "three", "four", "five"],
        )
        self.assertIn("@one, @two, @three", summary)
        self.assertNotIn("@four", summary)
        self.assertIn("+2 owners", summary)
        self.assertIn("/blob/" + "b" * 40 + "/.github/CODEOWNERS", summary)

        for ok in (
            "@flashinfer-bot API BREAK expected",
            "@flashinfer-bot API BREAK expected, reason: migration",
        ):
            self.assertEqual(parse_command(ok), "expected")
        for bad in (
            "@flashinfer-bot API BREAK expected, reason:   ",
            "@flashinfer-bot API BREAK expected, reason: ok\nextra",
            "@flashinfer-bot API BREAK expected please",
        ):
            self.assertIsNone(parse_command(bad))
        self.assertEqual(parse_command("@flashinfer-bot API BREAK revoke"), "revoke")
        self.assertFalse(can_approve("admin", "author", "author", "User"))
        self.assertFalse(can_approve("write", "owner", "author", "User"))


class ApiGateWorkflowSplitTest(unittest.TestCase):
    """Key contracts for split API gate workflows, approvals, base moves, and fallback."""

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
            "next_id": 100,
        }

        class FakeAPI:
            def request(self, method, path, data=None):
                if method == "GET" and path.endswith("/pulls/42"):
                    pr = state["pr"]
                    return {**pr, "head": dict(pr["head"]), "base": dict(pr["base"])}
                if method == "GET" and "/actions/runs/" in path:
                    return state["runs"][path.rsplit("/", 1)[-1]]
                if method == "GET" and "/collaborators/" in path:
                    login = path.split("/collaborators/", 1)[1].split("/", 1)[0]
                    return {
                        "role_name": "maintain",
                        "user": {"login": login, "type": "User"},
                    }
                if method == "GET" and "/issues/comments/" in path:
                    return state["comments"][int(path.rsplit("/", 1)[-1])]
                if method == "POST" and "/statuses/" in path:
                    state["next_id"] += 1
                    rec = {
                        "id": state["next_id"],
                        "sha": path.rsplit("/", 1)[-1],
                        "created_at": "2026-12-10T00:00:00Z",
                        "creator": {"login": "github-actions[bot]"},
                        **data,
                    }
                    state["statuses"].append(rec)
                    return rec
                if method == "POST" and "/reactions" in path:
                    cid = int(path.split("/issues/comments/", 1)[1].split("/", 1)[0])
                    state["reactions"].append((cid, data["content"]))
                    return data
                raise AssertionError(f"Unexpected API call: {method} {path}")

            def paginate(self, path):
                if path.endswith("/timeline"):
                    return list(state["timeline"])
                if "/statuses" in path:
                    sha = path.split("/commits/", 1)[1].split("/", 1)[0]
                    return [s for s in reversed(state["statuses"]) if s["sha"] == sha]
                return [state["pr"]]

        api = FakeAPI()

        def gate_for(run_id, event, workflow, payload=None):
            state["runs"][run_id] = {
                "event": event,
                "path": f".github/workflows/{workflow}",
                "repository": {"full_name": "org/repo"},
            }
            g = Gate(api, Context("org/repo", run_id, payload or {}))
            g.publish = lambda *a, **kw: {"posted": 0}
            return g

        def run_scan(
            run_id,
            report,
            expected_head,
            event="workflow_run",
            wf="pr-api-compatibility-report.yml",
        ):
            g = gate_for(run_id, event, wf)
            g.scan = lambda pr: dict(report)
            g.run_scan(42, expected_head=expected_head)

        def run_cmd(run_id, cid, body, report=None, *, scan=None, warning=None):
            c = {
                "id": cid,
                "body": body,
                "user": {"login": "maintainer", "type": "User"},
                "created_at": "2026-12-10T00:05:00Z",
                "updated_at": "2026-12-10T00:05:00Z",
                "html_url": f"https://github.com/org/repo/pull/42#issuecomment-{cid}",
            }
            state["comments"][cid] = c
            g = gate_for(
                run_id,
                "issue_comment",
                "ci-bot-commands.yml",
                {"action": "created", "issue": {"number": 42}, "comment": c},
            )
            if warning:
                g.warning = warning
            g.handle_command(scan=scan or (lambda pr: dict(report)))

        latest = lambda sha=None: [
            s
            for s in state["statuses"]
            if s["context"] == "API compatibility" and (sha is None or s["sha"] == sha)
        ][-1]["state"]
        return state, gate_for, run_scan, run_cmd, latest

    @staticmethod
    def _report(head_sha, base_sha="b" * 40, *, breaking=True, status="COMPLETE"):
        findings = (
            [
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
            ]
            if breaking
            else []
        )
        return {
            "execution_status": status,
            "base": base_sha,
            "head": head_sha,
            "findings": findings,
        }

    def test_workflows_split_and_shared_queue(self) -> None:
        wf = SCRIPTS_DIR.parents[1] / ".github/workflows"
        pr_wf = (wf / "pr-api-compatibility.yml").read_text()
        rep_wf = (wf / "pr-api-compatibility-report.yml").read_text()
        cmd_wf = (wf / "ci-bot-commands.yml").read_text()

        self.assertIn("permissions: {}", pr_wf)
        for bad in (
            "pull_request_target:",
            "actions/checkout@",
            "check_pr_api_diff.py",
        ):
            self.assertNotIn(bad, pr_wf)
        for req in (
            "workflow_run:",
            "workflow_dispatch:",
            "ref: ${{ github.event.repository.default_branch }}",
            "api_gate.py scan",
            "group: api-compatibility-${{ github.repository }}-${{ needs.resolve-pr.outputs.pr_number }}",
            "queue: max",
            "(failure() || cancelled()) && steps.scan.outcome != 'success'",
        ):
            self.assertIn(req, rep_wf)
        self.assertNotIn("owner: headOwner", rep_wf)
        self.assertIn(
            "group: api-compatibility-${{ github.repository }}-${{ github.event.issue.number }}",
            cmd_wf,
        )

    def test_approval_revoke_invalidation_and_provenance(self) -> None:
        h1, h2 = "a" * 40, "c" * 40
        state, gate_for, run_scan, run_cmd, latest = self._make_harness(head_sha=h1)
        r1 = self._report(h1)

        run_scan("10", r1, h1)
        self.assertEqual(latest(h1), "failure")
        run_cmd("11", 501, "@flashinfer-bot API BREAK expected, reason: planned", r1)
        self.assertEqual(latest(h1), "success")
        run_cmd("12", 502, "@flashinfer-bot API BREAK revoke", r1)
        self.assertEqual(latest(h1), "failure")
        run_scan("13", r1, h1)
        self.assertEqual(latest(h1), "failure")

        # Push h2 ignores stale h1 scan; new head, force-push ABA, and FAILED scan invalidate approval.
        run_cmd("14", 503, "@flashinfer-bot API BREAK expected", r1)
        state["pr"]["head"]["sha"] = h2
        stale = gate_for("15", "workflow_run", "pr-api-compatibility-report.yml")
        stale.scan = lambda pr: (_ for _ in ()).throw(AssertionError("stale head"))
        stale.run_scan(42, expected_head=h1)
        run_scan("16", self._report(h2), h2)
        self.assertEqual(latest(h2), "failure")

        state["pr"]["head"]["sha"] = h1
        state["timeline"].append({"event": "head_ref_force_pushed", "id": 999})
        run_scan("17", r1, h1)
        self.assertEqual(latest(h1), "failure")
        run_scan("18", self._report(h1, breaking=False, status="FAILED"), h1)
        self.assertEqual(latest(h1), "error")

        # workflow_dispatch & legacy pull_request_target scans satisfy trusted_scan; stale base warns+confused.
        for rid, base, ev, wf, cid in (
            (
                "20",
                "d" * 40,
                "workflow_dispatch",
                "pr-api-compatibility-report.yml",
                1601,
            ),
            ("21", "e" * 40, "pull_request_target", "pr-api-compatibility.yml", 1602),
        ):
            state["pr"]["base"]["sha"] = base
            rb = self._report(h1, base)
            run_scan(rid, rb, h1, event=ev, wf=wf)
            run_cmd(f"{rid}1", cid, "@flashinfer-bot API BREAK expected", rb)
            self.assertEqual(latest(h1), "success")

        state["pr"]["base"]["sha"] = "f" * 40
        warnings: list[str] = []
        run_cmd(
            "22",
            1603,
            "@flashinfer-bot API BREAK expected",
            scan=lambda pr: (_ for _ in ()).throw(AssertionError("no rescan")),
            warning=warnings.append,
        )
        self.assertTrue(any("workflow_dispatch" in w for w in warnings))
        self.assertIn((1603, "confused"), state["reactions"])

    def test_base_advance_resilience(self) -> None:
        h = "a" * 40
        state, gate_for, run_scan, run_cmd, latest = self._make_harness(head_sha=h)

        # run_scan retries once on base advance, writes error on repeated advance.
        n = [0]

        def move_once(pr):
            n[0] += 1
            if n[0] == 1:
                state["pr"]["base"]["sha"] = "d" * 40
            return self._report(h, pr["base"]["sha"], breaking=False)

        g1 = gate_for("30", "workflow_run", "pr-api-compatibility-report.yml")
        g1.scan = move_once
        g1.run_scan(42, expected_head=h)
        self.assertEqual((n[0], latest(h)), (2, "success"))

        def move_always(pr):
            n[0] += 1
            state["pr"]["base"]["sha"] = f"{n[0]:040x}"
            return self._report(h, pr["base"]["sha"], breaking=False)

        g2 = gate_for("31", "workflow_run", "pr-api-compatibility-report.yml")
        g2.scan = move_always
        g2.run_scan(42, expected_head=h)
        self.assertEqual(latest(h), "error")

        # evaluate_safely writes error when base moves during an exception.
        g3 = gate_for("32", "workflow_run", "pr-api-compatibility-report.yml")
        pr = g3.bind(g3.pull(42))

        def boom(p, r):
            state["pr"]["base"]["sha"] = "e" * 40
            raise RuntimeError("502")

        g3.evaluate = boom
        self.assertFalse(g3.evaluate_safely(pr, self._report(h, breaking=False)))
        self.assertEqual(latest(h), "error")

        # command_scan writes error on base advance and ignores non-main PRs.
        run_scan("33", self._report(h), h)
        run_cmd(
            "34",
            701,
            "@flashinfer-bot API BREAK expected",
            scan=lambda p: (
                state["pr"]["base"].update(sha="f" * 40) or self._report(h)
            ),
        )
        self.assertEqual(latest(h), "error")
        state["pr"]["base"]["ref"] = "release"
        before = len(state["statuses"])
        run_cmd(
            "35",
            702,
            "@flashinfer-bot API BREAK revoke",
            scan=lambda p: (_ for _ in ()).throw(AssertionError("non-main")),
        )
        self.assertEqual(len(state["statuses"]), before)

    def test_inline_status_fallback(self) -> None:
        wf = (
            SCRIPTS_DIR.parents[1] / ".github/workflows/pr-api-compatibility-report.yml"
        ).read_text()
        script = textwrap.dedent(
            re.search(
                r"python3 - <<'PYTHON'\n(.*?)\n[ \t]+PYTHON", wf, re.DOTALL
            ).group(1)
        )
        h = "a" * 40
        pr_state = {"state": "open", "head": {"sha": h}, "base": {"ref": "main"}}
        statuses = [{"context": "API compatibility", "state": "success"}]

        pr_url = "https://api.example/repos/org/repo/pulls/42"
        status_url = f"https://api.example/repos/org/repo/statuses/{h}"

        def fake_open(req, timeout=60):
            method, url = req.get_method(), req.full_url
            if (method, url) == ("GET", pr_url):
                return io.BytesIO(json.dumps(pr_state).encode())
            if (method, url) == ("POST", status_url):
                statuses.append(json.loads(req.data.decode()))
                return io.BytesIO(b"{}")
            raise AssertionError(f"Unexpected request: {method} {url}")

        def run(state_val, head=h):
            env = {
                "GH_TOKEN": "t",
                "GITHUB_API_URL": "https://api.example",
                "GITHUB_SERVER_URL": "https://github.com",
                "GITHUB_REPOSITORY": "org/repo",
                "GITHUB_RUN_ID": "7",
                "PR_NUMBER": "42",
                "HEAD_SHA": head,
                "API_GATE_STATE": state_val,
                "API_GATE_DESCRIPTION": state_val,
            }
            with (
                mock.patch.dict(os.environ, env),
                mock.patch("urllib.request.urlopen", side_effect=fake_open),
            ):
                exec(compile(script, "<api-inline>", "exec"), {})

        pair = lambda: (
            [s for s in statuses if s["context"] == "API compatibility"][-1]["state"],
            [s for s in statuses if s["context"] == "api-scan/pr-42"][-1]["state"],
        )
        run("pending")
        self.assertEqual(pair(), ("pending", "pending"))
        run("error")
        self.assertEqual(pair(), ("error", "error"))
        before = len(statuses)
        pr_state["head"]["sha"] = "c" * 40
        run("error")
        pr_state["head"]["sha"], pr_state["base"]["ref"] = h, "release"
        run("error")
        self.assertEqual(len(statuses), before)
        pr_state["base"]["ref"] = "main"
        run("pending", head="")
        self.assertEqual(pair(), ("pending", "pending"))


if __name__ == "__main__":
    unittest.main()
