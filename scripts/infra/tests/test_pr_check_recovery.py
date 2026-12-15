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
