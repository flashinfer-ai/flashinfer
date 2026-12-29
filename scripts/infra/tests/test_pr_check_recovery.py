"""CPU regressions for proof failures, optional evidence and API recovery."""

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/infra/pr_checks"))
import ai_test_scope as ai
import bot_run_rules as rules
import check_bot_run_request as bot
import test_check_bot_run_request as bot_tests
import test_check_pr_api_diff as api_tests
from merged_source import MergedSource
from pr_checks.api_gate import Gate
from pr_checks.github_api import GitHub, GitHubError
from tests.infra.test_sharding import test_ai_test_scope as scope_tests


class StalledBody(io.BytesIO):
    def read(self, *args):
        raise TimeoutError("response body timed out")


class RecoveryTests(unittest.TestCase):
    def test_unreadable_http_bodies_keep_status_and_safe_retry_policy(self):
        for method, status in (("GET", 503), ("POST", 503), ("GET", 403)):
            with self.subTest(method=method, status=status):
                client = GitHub("dummy", "https://api.example")
                body = StalledBody()
                client.opener = Mock()
                client.opener.open.side_effect = [
                    HTTPError("https://api.example/x", status, "failed", {}, body),
                    io.BytesIO(b'{"ok":true}'),
                ]
                with patch("pr_checks.github_api.time.sleep"):
                    if method == "GET" and status == 503:
                        self.assertEqual({"ok": True}, client.request(method, "x"))
                        self.assertEqual(2, client.opener.open.call_count)
                    else:
                        with self.assertRaises(GitHubError) as caught:
                            client.request(method, "x")
                        self.assertEqual(status, caught.exception.status)
                        self.assertEqual(1, client.opener.open.call_count)
                self.assertTrue(body.closed)
        for status in (401, 403):
            body = StalledBody()
            model = ai.InferenceHub(
                api_key="dummy", base_url="https://model.example/v1", model="test"
            )
            with (
                patch(
                    "urllib.request.urlopen",
                    side_effect=HTTPError(
                        "https://model.example/v1", status, "failed", {}, body
                    ),
                ),
                self.assertRaises(ai.InferenceServiceError) as caught,
            ):
                model.complete({}, "test")
            self.assertEqual(
                ("auth", status),
                (caught.exception.category, caught.exception.status_code),
            )
            self.assertTrue(body.closed)

    def test_optional_metadata_recovery_reserves_and_restores_deadline(self):
        client = ai.GitHub("org/repo")
        for remaining, calls in ((240, 1), (30, 0)):
            source = Mock()
            source.deadline = 1000 + remaining
            original = source.deadline
            client.deadline = original
            client._merged_source = source

            def recover(*args):
                self.assertLessEqual(source.deadline, original - 60)
                self.assertLessEqual(source.deadline, 1010)
                raise TimeoutError("optional metadata timeout")

            source.metadata_patches.side_effect = recover
            with patch("ai_test_scope.time.monotonic", return_value=1000):
                if calls:
                    with self.assertRaises(TimeoutError):
                        client.get_metadata_patches("base", "head")
                else:
                    self.assertEqual({}, client.get_metadata_patches("base", "head"))
            self.assertEqual(calls, source.metadata_patches.call_count)
            self.assertEqual(original, source.deadline)
        source.metadata_patches.side_effect = None
        source.metadata_patches.return_value = {"metadata": "ok"}
        client.deadline = source.deadline = 1240
        with patch("ai_test_scope.time.monotonic", return_value=1000):
            self.assertEqual(
                {"metadata": "ok"}, client.get_metadata_patches("base", "head")
            )
        self.assertEqual(1240, source.deadline)

    def test_ordinary_selection_keeps_metadata_recovery(self):
        fixture = scope_tests.PytestTargetSelectorTests()
        fixture.setUp()
        fixture.github.get_pr_files.return_value[0]["patch"] = None
        patch_text = "old mode 100644\nnew mode 100755\n(no content changes)"
        fixture.github.get_metadata_patches.return_value = {
            ("modified", None, "flashinfer/rope.py"): patch_text
        }
        result = fixture.selector.select(scope_tests.PR)
        self.assertEqual("selected", result.outcome)
        self.assertEqual(
            patch_text, fixture.inference.calls[0][0]["changed_files"][0]["patch"]
        )

    def test_optional_experimental_label_read_cannot_revoke_path_exemption(self):
        for path, expected in (
            ("flashinfer/experimental/example.py", "success"),
            ("flashinfer/rope.py", "error"),
        ):
            fixture = bot_tests.TransportTests()
            fixture.setUp()
            fixture.client.get_pr_files.return_value = [
                {"filename": path, "status": "modified"}
            ]
            fixture.client.python_sources_at.side_effect = bot.TargetSelectionError(
                "tree 502"
            )
            result = bot.run_pr(fixture.client, 42)
            self.assertEqual(expected, result.conclusion)
            if expected == "success":
                self.assertEqual("experimental_only", result.analysis["classification"])
            else:
                self.assertEqual("evidence_error", result.reason)

    def test_proofs_reject_depth_errors_and_lossy_numbers(self):
        with patch("bot_run_rules.json.loads", side_effect=RecursionError):
            self.assertFalse(rules.ci_metadata_change("{}", "{}"))
        with patch("bot_run_rules.ast.dump", side_effect=RecursionError):
            self.assertFalse(rules.python_documentation_change("x=1", "x=1"))
        for helper, source in (
            (rules.ci_metadata_change, '{"x":' + "[" * 1100 + "0" + "]" * 1100 + "}"),
            (rules.python_documentation_change, "x=" + "+".join(["1"] * 1500)),
        ):
            self.assertIsInstance(helper(source, source), bool)
        self.assertFalse(
            rules.ci_metadata_change('{"x":1.0}', '{"x":1.0000000000000001}')
        )
        self.assertFalse(
            rules.ci_metadata_change(
                '{"x":1.0,"remoteEnv":{}}',
                '{"x":1.0,"remoteEnv":{"FLASHINFER_SCAN_REPO_URL":"dummy"}}',
            )
        )
        self.assertTrue(
            rules.ci_metadata_change(
                '{"x":1}', '{"remoteEnv":{"FLASHINFER_SCAN_REPO_URL":"dummy"},"x":1}'
            )
        )
        for suffix in (".hh", ".hxx", ".hpp"):
            for root, expected in (
                ("ci/tests/", "bot_required"),
                ("csrc/", "gpu_required"),
            ):
                self.assertEqual(
                    expected,
                    rules.classify_bot_run(
                        [{"filename": root + "helper" + suffix, "status": "added"}], 1
                    )["classification"],
                )

    def test_abandoned_scan_does_not_leave_complete_artifact(self):
        fixture = api_tests.ApiGateWorkflowSplitTest()
        state, gate_for, *_ = fixture._make_harness(head_sha="a" * 40)
        gate = gate_for("80", "workflow_run", "pr-api-compatibility-report.yml")
        attempts = []

        def resolve(pr, env):
            attempts.append(pr["base"]["sha"])
            if len(attempts) > 1:
                raise RuntimeError("replacement scan failed")
            return pr["base"]["sha"], pr["head"]["sha"]

        def scanner(cmd, **kwargs):
            report = fixture._report("a" * 40, "b" * 40, breaking=False)
            Path(cmd[cmd.index("--report-json") + 1]).write_text(json.dumps(report))
            state["pr"]["base"]["sha"] = "d" * 40
            return SimpleNamespace(returncode=0, stderr="")

        gate.scan = Gate.scan.__get__(gate)
        gate._resolve_scan_commits = resolve
        with (
            tempfile.TemporaryDirectory() as tmp,
            api_tests.working_directory(Path(tmp)),
        ):
            Path("reports").mkdir()
            Path("reports/public-api.json").write_text(
                '{"execution_status":"COMPLETE"}'
            )
            with (
                patch("pr_checks.api_gate.subprocess.run", side_effect=scanner),
                self.assertRaisesRegex(RuntimeError, "replacement scan"),
            ):
                gate.run_scan(42, expected_head="a" * 40)
            self.assertEqual(2, len(attempts))
            self.assertFalse(Path("reports/public-api.json").exists())
            gate.scan = Mock(
                return_value=fixture._report("a" * 40, "d" * 40, breaking=False)
            )
            gate.evaluate_safely = Mock(return_value=True)
            gate.run_scan(42, expected_head="a" * 40)
            self.assertEqual(
                "d" * 40,
                json.loads(Path("reports/public-api.json").read_text())["base"],
            )

    def test_metadata_paths_and_source_preserve_carriage_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            git = lambda *args: subprocess.check_output(["git", *args], cwd=root)
            git("init", "-q")
            git("config", "user.name", "CI tests")
            git("config", "user.email", "tests@example.com")
            path = "test\rname.py"
            content = b"one\r\ntwo\rthree\n"
            (root / path).write_bytes(content)
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD").decode().strip()
            (root / path).chmod(0o755)
            git("add", ".")
            git("commit", "-qm", "mode change")
            head = git("rev-parse", "HEAD").decode().strip()
            source = MergedSource.__new__(MergedSource)
            source.root, source.env = root, dict(os.environ)
            source.deadline = time.monotonic() + 60
            source.tree_sha = git("rev-parse", "HEAD^{tree}").decode().strip()
            self.assertIn(("modified", None, path), source.metadata_patches(base, head))
            entry = source.tree(source.tree_sha)["tree"][0]
            self.assertEqual(path, entry["path"])
            self.assertEqual(content.decode(), source.blob(entry["sha"], 100))

    def test_workflow_dispatch_provenance_requires_default_branch(self):
        h = "a" * 40
        fixture = api_tests.ApiGateWorkflowSplitTest()
        state, _, run_scan, run_cmd, latest = fixture._make_harness(head_sha=h)
        report = fixture._report(h)
        for rid, cid, kwargs in (
            ("40", 801, {"head_branch": "feature"}),
            ("41", 802, {"head_repo": "fork/repo"}),
        ):
            run_scan(rid, report, h, event="workflow_dispatch", **kwargs)
            run_cmd(
                f"{rid}1",
                cid,
                "@flashinfer-bot API BREAK expected",
                scan=lambda _pr: (_ for _ in ()).throw(AssertionError("untrusted")),
            )
            self.assertEqual("failure", latest(h))
            self.assertIn((cid, "confused"), state["reactions"])
        run_scan("42", report, h, event="workflow_dispatch", head_branch="main")
        run_cmd("421", 803, "@flashinfer-bot API BREAK expected", report)
        self.assertEqual("success", latest(h))

    def test_stale_test_merge_base_falls_back_to_live_main(self):
        from pr_checks.api_gate import Context

        comp = api_tests.PrComparisonTest()
        with comp.repository(sync_main=True, change_pr_api=False) as snap:
            repo, stale_base, target, pr_head, old_merge = snap
            api_tests.run_git(repo, "remote", "add", "origin", str(repo))
            # Advance main with an API change after old_merge was built against target,
            # and sync the PR branch onto new_main while refs/pull/3/merge stays stale.
            api_tests.run_git(repo, "checkout", "-q", "main")
            main_api = repo / "flashinfer/main_api.py"
            main_api.write_text(main_api.read_text().replace("'new'", "'newer'"))
            api_tests.run_git(repo, "add", "flashinfer/main_api.py")
            api_tests.run_git(repo, "commit", "-qm", "advance main")
            new_main = api_tests.run_git(repo, "rev-parse", "HEAD")
            api_tests.run_git(repo, "checkout", "-q", "pr")
            api_tests.run_git(repo, "merge", "--no-ff", "main", "-m", "sync new main")
            synced_head = api_tests.run_git(repo, "rev-parse", "HEAD")
            # Build a stale test merge whose second parent is synced_head, first parent is old target.
            api_tests.run_git(repo, "checkout", "-q", "--detach", target)
            api_tests.run_git(
                repo, "merge", "--no-ff", synced_head, "-m", "stale test merge"
            )
            stale_merge = api_tests.run_git(repo, "rev-parse", "HEAD")
            api_tests.run_git(repo, "update-ref", "refs/pull/3/merge", stale_merge)
            api_tests.run_git(repo, "update-ref", "refs/pull/3/head", synced_head)
            api_tests.run_git(repo, "checkout", "-q", "--detach", new_main)
            api = Mock()
            api.request.return_value = {"object": {"sha": new_main}}
            gate = Gate(api, Context("org/repo", "1", {}))
            pr = {
                "number": 3,
                "base": {"sha": stale_base},
                "head": {"sha": synced_head},
            }
            with (
                api_tests.working_directory(repo),
                patch("pr_checks.api_gate.time.sleep"),
            ):
                resolved_base, resolved_head = gate._resolve_scan_commits(
                    pr, dict(os.environ)
                )
                report = gate.scan(pr)
            self.assertEqual((new_main, synced_head), (resolved_base, resolved_head))
            self.assertEqual("COMPLETE", report["execution_status"])
            self.assertEqual(new_main, report["base"])
            self.assertEqual([], report["findings"])

    def test_command_failures_after_pending_publish_error_status(self):
        h = "a" * 40
        fixture = api_tests.ApiGateWorkflowSplitTest()
        state, gate_for, run_scan, _, latest = fixture._make_harness(head_sha=h)
        report = fixture._report(h)
        run_scan("50", report, h)

        # 1. write_report failure in command_scan must clear pending to error.
        g1 = gate_for("51", "issue_comment", "ci-bot-commands.yml")
        pr = g1.bind(g1.pull(42))
        g1.write_report = Mock(side_effect=OSError("disk full"))
        self.assertIsNone(g1.command_scan(pr, lambda _p: dict(report)))
        self.assertEqual("error", latest(h))

        # 2. scan_context status failure in command_scan must clear pending to error.
        g2 = gate_for("52", "issue_comment", "ci-bot-commands.yml")
        real_status = g2.status

        def fail_scan_status(p, name, st, desc):
            if name == g2.scan_context(p) and st == "success":
                raise GitHubError(502, "bad gateway")
            return real_status(p, name, st, desc)

        g2.status = fail_scan_status
        self.assertIsNone(g2.command_scan(pr, lambda _p: dict(report)))
        self.assertEqual("error", latest(h))

        # 3. exception_context status failure in handle_command must clear pending to error.
        run_scan("53", report, h)
        c = {
            "id": 901,
            "body": "@flashinfer-bot API BREAK expected",
            "user": {"login": "maintainer", "type": "User"},
            "created_at": "2026-12-10T00:05:00Z",
            "updated_at": "2026-12-10T00:05:00Z",
            "html_url": "https://github.com/org/repo/pull/42#issuecomment-901",
        }
        state["comments"][901] = c
        g3 = gate_for(
            "54",
            "issue_comment",
            "ci-bot-commands.yml",
            {"action": "created", "issue": {"number": 42}, "comment": c},
        )
        real_status3 = g3.status

        def fail_exc_status(p, name, st, desc):
            if name == g3.exception_context(p) and st == "success":
                raise GitHubError(502, "bad gateway")
            return real_status3(p, name, st, desc)

        g3.status = fail_exc_status
        g3.handle_command(scan=lambda _p: dict(report))
        self.assertEqual("error", latest(h))
        self.assertNotIn((901, "+1"), state["reactions"])
