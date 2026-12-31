"""CPU-only tests for the bot-response merge gate; never execute PR code."""

import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/infra/pr_checks"))
import check_bot_run_request as gate


def comment(body, bot=False, ident=1, pr_number=42):
    return {
        "id": ident,
        "body": body,
        "user": {
            "login": "flashinfer-bot" if bot else "contributor",
            "id": 236526959 if bot else 12,
        },
        "html_url": f"https://github.com/flashinfer-ai/flashinfer/pull/{pr_number}#issuecomment-{ident}",
    }


ACK = "Internal MR [!3051](https://ci.example.invalid/flashinfer/-/merge_requests/3051) has been created, and the CI pipeline [#84885886](https://ci.example.invalid/flashinfer-ci/-/pipelines/84885886) is currently running."
ADVICE = "**AI found no pytest-applicable behavior change** (PR head `3ac003a01b20`):\n\nNo CI pipeline was started. Choose test paths with `/bot run tests/<dir-or-file>`."


def analysis(kind="gpu_required"):
    return {
        "classification": kind,
        "reason": "Changed backend dispatch"
        if kind == "gpu_required"
        else "Pure CPU helper",
        "evidence_paths": ["flashinfer/rope.py"],
    }


class GateTests(unittest.TestCase):
    def test_command_and_bot_response_matching(self):
        for body in ("/bot run", "/bot  run xxx test", "/BOT\trun tests/a.py"):
            self.assertTrue(gate.is_run_command(body), body)
        for body in (
            "/bot runner",
            "Use /bot run",
            "> /bot run",
            "`/bot run`",
            "@flashinfer-bot run",
        ):
            self.assertFalse(gate.is_run_command(body), body)

        for reply in (
            ACK,
            ADVICE,
            "**Test scope**\nDetails\n\n---\n\n" + ACK,
            "**Stacked PR** (2 of 3)\n\n" + ADVICE,
            "Invalid `/bot run` path(s): xxx",
            "@user is not authorized to trigger this CI job.",
            "**Mirroring Failed**\n\nFailed to mirror PR to internal CI.",
            "MR [!3051](https://ci.example.invalid/flashinfer/-/merge_requests/3051) trigger failed.",
            "**Warning**: Failed to sync latest changes.",
        ):
            analyze = Mock(side_effect=AssertionError("Should skip LLM"))
            res = gate.evaluate([comment("/bot run"), comment(reply, True, 2)], analyze)
            self.assertEqual(
                ("success", "bot_response_found"), (res.conclusion, res.reason)
            )
            analyze.assert_not_called()

        from ai_test_scope import TargetSelection

        public_note = TargetSelection(
            [], outcome="no_pytest_change", reason="Docs only"
        ).note("a" * 40)
        forged = comment(ACK, True)
        forged["user"]["id"] = 12
        for bad in (
            comment(ACK),
            forged,
            comment("Documentation check complete", True),
            comment(ADVICE.replace("/bot run", "@flashinfer-bot run"), True),
            comment("> " + ACK, True),
            comment(ADVICE + "\n<!-- flashinfer-bot:ci-bot-commands-note -->", True),
            comment(public_note, True),
        ):
            self.assertEqual(
                "failure",
                gate.evaluate(
                    [comment("/bot run"), bad], lambda: analysis()
                ).conclusion,
            )

    def test_evaluate_verdicts(self):
        self.assertEqual(
            "command_missing", gate.evaluate([], lambda: analysis()).reason
        )
        waiting = gate.evaluate([comment("/bot run all")], lambda: analysis())
        self.assertEqual(
            ("failure", "waiting_for_bot"), (waiting.conclusion, waiting.reason)
        )
        for kind in ("cpu_only", "docs_only", "benchmark_only", "experimental_only"):
            self.assertEqual(
                "success", gate.evaluate([], lambda k=kind: analysis(k)).conclusion
            )
        self.assertEqual(
            "failure", gate.evaluate([], lambda: analysis("unknown")).conclusion
        )
        err = gate.evaluate(
            [], Mock(side_effect=gate.TargetSelectionError("timed out"))
        )
        self.assertEqual("failure", err.conclusion)
        self.assertIn("timed out", err.summary)


class DeterministicRuleTests(unittest.TestCase):
    @staticmethod
    def _mod(*paths):
        return [{"filename": p, "status": "modified"} for p in paths]

    @staticmethod
    def _rename(old, new):
        return {"filename": new, "previous_filename": old, "status": "renamed"}

    def test_exempt_stable_cuda_and_unmatched_routing(self):
        from bot_run_rules import classify_deterministic

        for changed, expected in (
            (self._mod("benchmarks/routines/attention.py"), "benchmark_only"),
            (self._mod("tests/cpu/test_utils.py"), "cpu_only"),
            (self._mod("benchmarks/b.py", "tests/cpu/t.py", "docs/g.rst"), "cpu_only"),
            (
                self._mod("csrc/README.md", "flashinfer/experimental/foo.py"),
                "experimental_only",
            ),
            (
                self._mod("csrc/tvm_ffi_utils.h", "flashinfer/experimental/foo.py"),
                "gpu_required",
            ),
            ([self._rename("csrc/foo.cu", "csrc/bar.cu")], "gpu_required"),
            (
                [
                    self._rename("csrc/foo.cu", "csrc/experimental/foo.cu"),
                    *self._mod("include/flashinfer/bar.cuh"),
                ],
                "gpu_required",
            ),
            (self._mod(".github/CODEOWNERS"), "docs_only"),
            (self._mod(".github/workflows/pr-test.yml"), "docs_only"),
            (
                self._mod(
                    ".github/CODEOWNERS",
                    ".github/labeler.yml",
                    ".github/ISSUE_TEMPLATE/bug_report.yml",
                    "CODEOWNERS",
                    "docs/CODEOWNERS",
                    "NOTICE",
                    "LICENSE.deepep.txt",
                    "licenses/LICENSE.kda-for-kda",
                    "docs/guide.md",
                ),
                "docs_only",
            ),
            (self._mod(".github/CODEOWNERS", "csrc/foo.cu"), "gpu_required"),
        ):
            self.assertEqual(
                expected,
                classify_deterministic(changed, len(changed))["classification"],
            )

        for ambiguous in (
            self._mod("flashinfer/rope.py"),
            self._mod(".github/CODEOWNERS", "flashinfer/rope.py"),
            self._mod(".github/workflows/pr-test.yml", "flashinfer/rope.py"),
            self._mod("flashinfer/jit/attention/modules.py"),
            self._mod("LICENSE.py"),
            self._mod("licenses/check.py"),
            self._mod("tests/attention/test_rope.py"),
            [self._rename("csrc/foo.cu", "csrc/experimental/foo.cu")],
            [
                self._rename(
                    "flashinfer/backend.py", "flashinfer/experimental/backend.py"
                )
            ],
        ):
            self.assertIsNone(classify_deterministic(ambiguous, len(ambiguous)))

        self.assertFalse(gate.docs_only([self._rename("kernel.cu", "docs/new.md")], 1))
        self.assertFalse(gate.docs_only([{"filename": "docs/new.md"}], 2))
        self.assertFalse(gate.docs_only([{"filename": "docs/setup.py"}], 1))

    def test_python_doc_only_ast_vs_code_and_directives(self):
        from bot_run_rules import classify_deterministic

        p = "flashinfer/experimental/a/feature.py"
        changed = [{"filename": p, "status": "modified"}]
        src = lambda b, a: lambda _ps: (x for x in [(p, (b, a))])
        res = classify_deterministic(
            changed,
            1,
            src(
                'def f():\n    """Old."""\n    return 1\n',
                'def f():\n    """New."""\n    # c\n    return 1\n',
            ),
        )
        self.assertEqual("docs_only", res["classification"])
        for after in ("launch(2)\n", "launch(1)  # type: ignore\n"):
            r = classify_deterministic(changed, 1, src("launch(1)\n", after))
            self.assertEqual("experimental_only", r["classification"])


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.pr = {
            "number": 42,
            "state": "open",
            "base": {"ref": "main"},
            "head": {"sha": "a" * 40},
            "changed_files": 1,
        }
        self.run_url = "https://github.com/upstream/flashinfer/actions/runs/99"
        self.client = Mock()
        self.client.deadline = time.monotonic() + 540
        self.client.get_pr_details.side_effect = lambda n: copy.deepcopy(self.pr)
        self.client.get_current_base_sha.return_value = "b" * 40
        self.client.comments.return_value = []
        self.client.shared_head.return_value = False
        self.client.has_bot_response_success.return_value = False
        self.client.run_url.return_value = self.run_url
        self.client.get_pr_files.return_value = [
            {"filename": "README.md", "status": "modified"}
        ]
        self.client.get_pr_files_at.side_effect = lambda pr, base: (
            self.client.get_pr_files(pr["number"])
        )
        self.client.python_sources_at.return_value = {}
        self.client.python_sources_at.side_effect = lambda *_: (
            x for x in self.client.python_sources_at.return_value.items()
        )
        self.publisher = gate.Client("upstream/flashinfer")
        self.publisher.get_current_base_sha = self.client.get_current_base_sha
        self.publisher.request = Mock(return_value={})
        self.client.set_status.side_effect = self.publisher.set_status

    def stack(self, size=3):
        self.client.repository = self.publisher.repository
        repo = {"id": 1, "full_name": self.client.repository}
        members = []
        base = "main"
        for i in range(size):
            head = f"layer-{i}"
            members.append(
                {
                    **self.pr,
                    "number": 41 + i,
                    "base": {"ref": base, "repo": repo},
                    "head": {"ref": head, "repo": repo, "sha": f"{i + 1:040x}"},
                    "stack": {
                        "number": 7,
                        "base": {"ref": "main"},
                        "position": i + 1,
                        "size": size,
                    },
                }
            )
            base = head
        self.client.get_pr_details.side_effect = lambda n: copy.deepcopy(
            members[n - 41]
        )
        self.client.request.return_value = {
            "number": 7,
            "open": True,
            "base": {"ref": "main"},
            "pull_requests": copy.deepcopy(members),
        }
        return members

    def test_stack_evidence_and_status_belong_to_each_head(self):
        for size in (2, 3):
            members = self.stack(size)
            self.client.get_pr_files.return_value = [{"filename": "csrc/kernel.cu"}]
            self.client.get_pr_files_at.reset_mock()
            replies = {
                41: [comment(ACK, True, pr_number=41)],
                42: [comment("/bot run")],
                43: [comment("**Stacked PR** (3 of 3)\n\n" + ACK, True, pr_number=43)],
            }
            self.client.comments.side_effect = replies.__getitem__
            for member in members:
                expected = "failure" if member["number"] == 42 else "success"
                with self.subTest(size=size, number=member["number"]):
                    self.publisher.request.reset_mock()
                    self.client.comments.reset_mock()
                    sha = member["head"]["sha"]
                    result = gate.run_pr(
                        self.client, member["number"], expected_head=sha
                    )
                    self.client.comments.assert_called_once_with(member["number"])
                    self.assertEqual(expected, result.conclusion)
                    self.assertIn(
                        f"/pull/{member['number']}#issuecomment-", result.summary
                    )
                    writes = self.publisher.request.call_args_list
                    self.assertEqual(expected, writes[-1].args[2]["state"])
                    for write in writes:
                        self.assertEqual(
                            f"repos/upstream/flashinfer/statuses/{sha}", write.args[0]
                        )
                        self.assertEqual(gate.STATUS_CONTEXT, write.args[2]["context"])
            self.client.get_pr_files_at.assert_called_once_with(members[1], "b" * 40)
            self.client.request.assert_called_with("repos/upstream/flashinfer/stacks/7")

    def test_stack_retains_merged_layers_before_the_open_root(self):
        self.stack()
        merged, root, _ = self.client.request.return_value["pull_requests"]
        merged.update(state="closed", merged_at="2026-12-20T12:00:00Z")
        root["base"]["ref"] = "main"
        self.client.comments.return_value = [comment(ACK, True, pr_number=43)]
        self.assertEqual("bot_response_found", gate.run_pr(self.client, 43).reason)
        self.client.comments.assert_called_once_with(43)
        merged["merged_at"] = None
        with self.assertRaises(gate.TargetSelectionError):
            gate.run_pr(self.client, 43)

    def test_non_main_requires_a_same_repository_stack_targeting_main(self):
        pr = self.stack()[2]
        fork = {"id": 2, "full_name": "fork/flashinfer"}
        for item, change in (
            (pr, {"stack": None}),
            (pr["stack"]["base"], {"ref": "release"}),
            (pr["head"], {"repo": fork}),
            (pr["base"], {"repo": fork}),
            (pr, {"state": "closed"}),
        ):
            with self.subTest(change=change), patch.dict(item, change):
                self.assertIsNone(gate.run_pr(self.client, 43))
        self.client.request.assert_not_called()
        self.client.comments.assert_not_called()
        self.publisher.request.assert_not_called()

    def test_unverifiable_stack_stops_before_evidence_or_publication(self):
        pr = self.stack()[2]
        snapshot = self.client.request.return_value
        root, middle, top = snapshot["pull_requests"]
        for item, change in (
            (pr["head"], {"repo": None}),
            (root["base"], {"ref": "release"}),
            (middle["head"], {"ref": root["head"]["ref"]}),
            (middle["head"], {"repo": {"id": 2}}),
            (middle, {"state": "closed"}),
            (middle, {"number": root["number"]}),
            (top["head"], {"sha": "f" * 40}),
            (snapshot, {"pull_requests": [root, top]}),
            (snapshot, {"pull_requests": [root, middle]}),
            (snapshot, {"errors": [{}]}),
        ):
            with (
                self.subTest(fields=change.keys()),
                patch.dict(item, change),
                self.assertRaises(gate.TargetSelectionError),
            ):
                gate.run_pr(self.client, 43)
        deep = self.stack(gate.MAX_STACK_DEPTH + 1)
        with self.assertRaises(gate.TargetSelectionError):
            gate.run_pr(self.client, deep[-1]["number"])
        self.stack()
        self.client.request.side_effect = gate.TargetSelectionError("stack unavailable")
        with self.assertRaisesRegex(gate.TargetSelectionError, "stack unavailable"):
            gate.run_pr(self.client, 43)
        self.client.comments.assert_not_called()
        self.publisher.request.assert_not_called()

    def test_stack_retry_rechecks_membership_and_expected_head(self):
        pr = self.stack()[1]
        original = {**pr, "base": {"ref": "main"}}
        self.client.get_pr_details.side_effect = [original, pr, pr, pr]
        self.client.comments.return_value = [comment(ACK, True)]
        result = gate.run_pr(self.client, 42, expected_head=pr["head"]["sha"])
        self.assertEqual("bot_response_found", result.reason)
        self.assertEqual(
            ["failure", "success"],
            [c.args[2]["state"] for c in self.publisher.request.call_args_list],
        )
        for latest in (
            {**pr, "stack": None},
            {**pr, "head": {**pr["head"], "sha": "d" * 40}},
        ):
            self.client.get_pr_details.side_effect = [pr, latest]
            result = gate.run_pr(self.client, 42, expected_head=pr["head"]["sha"])
            self.assertEqual("stale_evaluation", result.reason)
            self.assertNotIn("Re-evaluating", result.summary)

    def test_shared_head_sweep_includes_only_eligible_matches(self):
        lower, upper = self.stack(2)
        sha = upper["head"]["sha"]
        peer = {**lower, "head": {**lower["head"], "sha": sha}}
        client = self.publisher
        client.get_pr_details = Mock(side_effect=lambda n: {41: peer, 42: upper}[n])
        page = {
            "nodes": [
                {"number": 44, "headRefOid": "b" * 40},
                {"number": 42, "headRefOid": sha},
                {"number": 41, "headRefOid": sha},
            ],
            "pageInfo": {"hasNextPage": False},
        }

        def lookup(endpoint, **kwargs):
            if endpoint == "graphql":
                self.assertNotIn('baseRefName: "main"', kwargs["data"]["query"])
                return {"data": {"repository": {"pullRequests": page}}}
            return self.client.request(endpoint)

        client.request.side_effect = lookup
        self.assertTrue(client.shared_head(peer))
        self.assertTrue(client.shared_head(upper))
        peer["base"] = {"ref": "release"}
        peer["stack"] = None
        self.assertFalse(client.shared_head(upper))
        self.client.request.side_effect = gate.TargetSelectionError("stack unavailable")
        with self.assertRaises(gate.TargetSelectionError):
            client.shared_head(upper)
        peer["base"] = {"ref": "main"}
        with self.assertRaises(gate.TargetSelectionError):
            client.shared_head(peer)

    def test_status_lifecycle_cli_exit_codes_and_redaction(self):
        # Single status gate links to run summary; docs fast-path never invokes LLM or check-runs.
        res = gate.run_pr(self.client, 42)
        self.assertEqual(
            ("docs_only", 2), (res.reason, self.publisher.request.call_count)
        )
        last = self.publisher.request.call_args.args[2]
        self.assertEqual(
            (gate.STATUS_CONTEXT, "success", self.run_url),
            (last["context"], last["state"], last["target_url"]),
        )
        self.assertFalse(
            any(
                "/check-runs" in c.args[0]
                for c in self.publisher.request.call_args_list
            )
        )

        # CLI lifecycle on stable CUDA change: missing -> waiting -> bot reply, all exit 0.
        self.client.get_pr_files.return_value = [
            {"filename": "csrc/tvm_ffi_utils.h", "status": "modified"}
        ]
        for comments, st, desc in (
            ([], "failure", "Bot run required"),
            ([comment("/bot run", False, 10)], "failure", "Waiting for flashinfer-bot"),
            (
                [comment("/bot run", False, 10), comment(ACK, True, 11)],
                "success",
                "Bot response found",
            ),
        ):
            self.client.comments.return_value = comments
            with patch.object(gate, "Client", return_value=self.client):
                self.assertEqual(
                    0, gate.main(["--repo", "upstream/flashinfer", "--pr", "42"])
                )
            p = self.publisher.request.call_args.args[2]
            self.assertEqual((st, desc), (p["state"], p["description"]))

        # Status publication error propagates non-zero.
        self.publisher.request.side_effect = gate.TargetSelectionError("POST failed")
        with (
            patch.object(gate, "Client", return_value=self.client),
            self.assertRaises(gate.TargetSelectionError),
        ):
            gate.main(["--repo", "upstream/flashinfer", "--pr", "42"])

        # Diagnostic redacts secrets and blocks workflow-command injection; description bounded to 140 chars.
        self.publisher.request.side_effect = None
        self.client.comments.return_value = []
        self.client.get_pr_files.return_value = [
            {"filename": "flashinfer/rope.py", "status": "modified"}
        ]
        secret = "private-inference-credential"
        impact = {
            **analysis("unknown"),
            "reason": secret + "\n::error::bad " + "x" * 2000,
        }
        out = io.StringIO()
        with (
            patch.dict(os.environ, {"GH_TOKEN": secret}),
            patch.object(gate, "classify_bot_run", return_value=impact),
            contextlib.redirect_stdout(out),
        ):
            gate.run_pr(self.client, 42)
        self.assertNotIn(secret, out.getvalue())
        self.assertNotIn("\n::error::", out.getvalue())
        c = gate.Client("upstream/flashinfer")
        c.request = Mock()
        c.set_status(self.pr, "failure", "x" * 200, "https://example/run")
        self.assertEqual(140, len(c.request.call_args.args[2]["description"]))

    def test_pure_rules_never_construct_a_model(self):
        import ai_test_scope

        examples = json.loads(
            (Path(__file__).with_name("fixtures") / "bot_run_rules.json").read_text()
        )
        with (
            patch.object(
                ai_test_scope,
                "InferenceHub",
                side_effect=AssertionError("inference forbidden"),
            ),
            patch.object(
                ai_test_scope,
                "PytestTargetSelector",
                side_effect=AssertionError("selection forbidden"),
            ),
            patch.dict(os.environ, {"INFERENCE_API_KEY": ""}),
        ):
            for case in examples:
                changed, state, kind = (
                    case["files"],
                    case["state"],
                    case["classification"],
                )
                with self.subTest(changed=changed):
                    self.pr["changed_files"] = case.get("expected_count", len(changed))
                    self.client.get_pr_files.return_value = changed
                    self.client.python_sources_at.return_value = dict(
                        case.get("sources", [])
                    )
                    result = gate.run_pr(self.client, 42)
                    self.assertEqual(
                        (state, kind),
                        (result.conclusion, result.analysis["classification"]),
                    )
        workflow = (ROOT / ".github/workflows/bot-run-request-check.yml").read_text()
        self.assertNotIn("INFERENCE_API_KEY", workflow)
        self.assertNotIn("CI_BOT_TARGET_MODEL", workflow)

    def test_bot_reply_fast_path_and_deletion_recomputes(self):
        self.client.comments.return_value = [comment(ACK, True, 11)]
        self.client.get_current_base_sha.side_effect = gate.TargetSelectionError(
            "Base down"
        )
        self.client.get_pr_files.side_effect = AssertionError("Should skip diff")
        res = gate.run_pr(self.client, 42)
        self.assertEqual(
            ("success", "bot_response_found"), (res.conclusion, res.reason)
        )
        self.assertEqual(1, self.publisher.request.call_count)

        # Bot deletes its reply -> recomputes full evaluation and fails closed.
        self.publisher.request.reset_mock()
        self.client.get_current_base_sha.side_effect = None
        self.client.get_pr_files.side_effect = None
        self.client.comments.return_value = [comment("/bot run", False, 10)]
        self.client.get_pr_files.return_value = [
            {"filename": "csrc/tvm_ffi_utils.h", "status": "modified"}
        ]
        res = gate.run_pr(self.client, 42)
        self.assertEqual(("failure", "waiting_for_bot"), (res.conclusion, res.reason))
        self.assertEqual(
            ["pending", "failure"],
            [c.args[2]["state"] for c in self.publisher.request.call_args_list],
        )

    def test_read_errors_and_deadline_budget_complete_failure(self):
        err = gate.TargetSelectionError
        for attr, val in (
            ("comments", err("Comments")),
            ("get_current_base_sha", err("Base")),
            ("get_current_base_sha", ["b" * 40, err("PubBase")]),
            ("get_pr_details", [self.pr, err("Final")]),
            ("get_pr_files_at", err("Compare")),
            ("python_sources_at", err("Blob")),
        ):
            self.setUp()
            if attr == "python_sources_at":
                self.client.get_pr_files.return_value = [
                    {"filename": "flashinfer/rope.py", "status": "modified"}
                ]
            getattr(self.client, attr).side_effect = val
            res = gate.run_pr(self.client, 42)
            self.assertEqual(("error", "evidence_error"), (res.conclusion, res.reason))
            self.assertEqual("error", self.publisher.request.call_args.args[2]["state"])
        src_client = gate.Client("upstream/flashinfer")
        src_client._comparison = ("b" * 40, self.pr["head"]["sha"], "c" * 40)
        src_client.request = Mock(side_effect=err("Tree 502"))
        with self.assertRaises(err):
            list(src_client.python_sources_at(self.pr, "b" * 40, {"a.py"}))

        # Preserve prior verified "Bot response found" success on evidence_error (except edit/delete).
        self.setUp()
        self.client.comments.side_effect = err("Comments")
        self.client.has_bot_response_success.return_value = True
        kept = gate.run_pr(
            self.client, 42, event_name="issue_comment", comment_action="created"
        )
        self.assertEqual(
            ("success", "preserved_bot_response"), (kept.conclusion, kept.reason)
        )
        self.assertEqual(0, self.publisher.request.call_count)
        deleted = gate.run_pr(
            self.client, 42, event_name="issue_comment", comment_action="deleted"
        )
        self.assertEqual(
            ("error", "evidence_error"), (deleted.conclusion, deleted.reason)
        )
        self.assertEqual("error", self.publisher.request.call_args.args[2]["state"])

        # Client.has_bot_response_success accepts only github-actions[bot] "Bot response found" success.
        c = gate.Client("upstream/flashinfer")
        c.pages = Mock(
            return_value=[
                {
                    "id": 1,
                    "context": gate.STATUS_CONTEXT,
                    "state": "success",
                    "description": "Bot response found",
                    "creator": {"login": "github-actions[bot]"},
                },
                {
                    "id": 2,
                    "context": gate.STATUS_CONTEXT,
                    "state": "success",
                    "description": "Bot run not required",
                    "creator": {"login": "github-actions[bot]"},
                },
            ]
        )
        self.assertFalse(c.has_bot_response_success(self.pr))
        c.pages.return_value.pop()
        self.assertTrue(c.has_bot_response_success(self.pr))

        # Expired evidence deadline still gets an independent publication budget.
        self.setUp()
        observed = []

        def expired(pr):
            self.client.deadline = time.monotonic() - 1
            raise err("Expired")

        self.client.get_current_base_sha.side_effect = expired
        self.client.set_status.side_effect = lambda pr, st, d, u=None, **kw: (
            observed.append(self.client.deadline) if st != "pending" else None
        )
        self.assertEqual("error", gate.run_pr(self.client, 42).conclusion)
        self.assertGreater(observed[0], time.monotonic())

    def test_head_base_races_expected_head_and_shared_head(self):
        # 1. Push during analysis retries on new head without publishing old success.
        latest = {**self.pr, "head": {"sha": "c" * 40}}
        self.client.get_pr_details.side_effect = [self.pr, latest, latest, latest]
        self.assertEqual("success", gate.run_pr(self.client, 42).conclusion)
        non_pending = [
            (c.args[0].rsplit("/", 1)[-1], c.args[2]["state"])
            for c in self.publisher.request.call_args_list
            if c.args[2]["state"] != "pending"
        ]
        self.assertEqual([("a" * 40, "failure"), ("c" * 40, "success")], non_pending)

        # 2. Base advance retries once then succeeds; repeated advance terminates with stale_evaluation.
        self.setUp()
        self.client.get_current_base_sha.side_effect = ["b" * 40] + ["c" * 40] * 3
        self.assertEqual("success", gate.run_pr(self.client, 42).conclusion)
        self.setUp()
        self.client.get_current_base_sha.side_effect = [
            "b" * 40,
            "c" * 40,
            "c" * 40,
            "d" * 40,
        ]
        self.assertEqual("stale_evaluation", gate.run_pr(self.client, 42).reason)

        # 3. expected_head mismatch skips; mid-eval push away from expected_head does not retry.
        self.setUp()
        self.assertIsNone(gate.run_pr(self.client, 42, expected_head="c" * 40))
        self.assertEqual(0, self.publisher.request.call_count)
        self.client.get_pr_details.side_effect = [copy.deepcopy(self.pr), latest]
        stale = gate.run_pr(self.client, 42, expected_head="a" * 40)
        self.assertEqual("stale_evaluation", stale.reason)
        self.assertNotIn("Re-evaluating", stale.summary)
        with self.assertRaises(SystemExit):
            gate.main(
                ["--repo", "upstream/flashinfer", "--pr", "42", "--head-sha", "bad"]
            )

        # 4. shared_head fails closed both pre-write and post-write.
        self.setUp()
        self.client.shared_head.return_value = True
        sh = gate.run_pr(self.client, 42)
        self.assertEqual(("failure", "shared_head"), (sh.conclusion, sh.reason))
        self.publisher.request.reset_mock()
        self.client.shared_head.side_effect = [False, True]
        self.assertEqual("shared_head", gate.run_pr(self.client, 42).reason)
        self.assertEqual(
            ["pending", "success", "failure"],
            [c.args[2]["state"] for c in self.publisher.request.call_args_list],
        )

        self.publisher.request.reset_mock()
        self.client.shared_head.side_effect = [
            False,
            gate.TargetSelectionError("incomplete head lookup"),
        ]
        self.assertEqual("evidence_error", gate.run_pr(self.client, 42).reason)
        self.assertEqual(
            ["pending", "success", "error"],
            [c.args[2]["state"] for c in self.publisher.request.call_args_list],
        )

    def test_shared_head_follows_pages_and_rejects_incomplete_data(self):
        client = gate.Client("upstream/flashinfer")
        head = "a" * 40

        def page(number, more, sha=head):
            return {
                "data": {
                    "repository": {
                        "pullRequests": {
                            "nodes": [{"number": number, "headRefOid": sha}],
                            "pageInfo": {
                                "hasNextPage": more,
                                "endCursor": "next" if more else None,
                            },
                        }
                    }
                }
            }

        pr = self.pr
        client.get_pr_details = Mock(side_effect=lambda n: {**self.pr, "number": n})
        with (
            patch.object(
                gate.subprocess,
                "run",
                side_effect=[
                    subprocess.CalledProcessError(1, ["gh", "api", "graphql"]),
                    Mock(stdout=json.dumps(page(42, True))),
                    Mock(stdout=json.dumps(page(43, False))),
                ],
            ) as run,
            patch.object(gate.time, "sleep"),
        ):
            self.assertTrue(client.shared_head(pr))
        self.assertEqual(
            [None, None, "next"],
            [
                json.loads(call.kwargs["input"])["variables"]["cursor"]
                for call in run.call_args_list
            ],
        )
        client.request = Mock(return_value=page(42, False))
        self.assertFalse(client.shared_head(pr))
        client.request = Mock(return_value=page(44, False, sha="b" * 40))
        with self.assertRaises(gate.TargetSelectionError):
            client.shared_head(pr)
        malformed = page(42, False)
        malformed["data"]["repository"]["pullRequests"]["nodes"] = {}
        client.request = Mock(side_effect=[page(42, True), malformed])
        with self.assertRaises(gate.TargetSelectionError):
            client.shared_head(pr)
        client.request = Mock(return_value={**page(42, False), "errors": [{}]})
        with self.assertRaises(gate.TargetSelectionError):
            client.shared_head(pr)

    def test_pinned_compare_and_comment_pagination(self):
        client = gate.Client("upstream/flashinfer")
        client.request = Mock(
            return_value={
                "base_commit": {"sha": "b" * 40},
                "files": [{"filename": "README.md"}],
            }
        )
        self.assertEqual(
            "README.md", client.get_pr_files_at(self.pr, "b" * 40)[0]["filename"]
        )
        client.request.return_value["files"] = []
        with self.assertRaises(gate.TargetSelectionError):
            client.get_pr_files_at(self.pr, "b" * 40)

        client.request = Mock(side_effect=[[comment("x")] * 100, [comment(ACK, True)]])
        self.assertEqual(101, len(client.comments(42)))
        self.assertIn("page=2", client.request.call_args.args[0])

    def test_merged_source_metadata_patches_on_blobless_repo(self):
        from merged_source import MergedSource

        with tempfile.TemporaryDirectory() as tmp:
            repo, blobless = Path(tmp) / "src", Path(tmp) / "blobless"
            repo.mkdir()
            env = {
                **os.environ,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_AUTHOR_NAME": "T",
                "GIT_AUTHOR_EMAIL": "t@e",
                "GIT_COMMITTER_NAME": "T",
                "GIT_COMMITTER_EMAIL": "t@e",
            }
            git = lambda cwd, *a: subprocess.run(
                ["git", *a],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

            def write(rel, content):
                p = repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(
                    content if isinstance(content, bytes) else content.encode()
                )

            git(repo, "init", "--quiet")
            git(repo, "config", "uploadpack.allowFilter", "true")
            write("include/flashinfer/experimental/q.cuh", "struct Q {};\n")
            write("scripts/run.sh", "#!/bin/sh\n")
            write("old/__init__.py", b"")
            write("flashinfer/rope.py", "x = 1\n")
            write("data/w.bin", b"\x00\x01" * 20)
            git(repo, "add", "-A")
            git(repo, "commit", "-q", "-m", "base")
            base_sha = git(repo, "rev-parse", "HEAD")

            (repo / "csrc/experimental").mkdir(parents=True)
            git(
                repo,
                "mv",
                "include/flashinfer/experimental/q.cuh",
                "csrc/experimental/q.cuh",
            )
            os.chmod(repo / "scripts/run.sh", 0o755)
            write("new/__init__.py", b"")
            git(repo, "rm", "-q", "old/__init__.py")
            write("flashinfer/rope.py", "x = 2\n")
            write("data/w.bin", b"\xff\x01" * 20)
            git(repo, "add", "-A")
            git(repo, "commit", "-q", "-m", "head")
            head_sha = git(repo, "rev-parse", "HEAD")

            git(
                tmp,
                "clone",
                "--bare",
                "--filter=blob:none",
                f"file://{repo}",
                str(blobless),
            )
            git(blobless, "remote", "remove", "origin")
            self.assertNotIn(
                "blob",
                git(
                    blobless,
                    "cat-file",
                    "--batch-check=%(objecttype)",
                    "--batch-all-objects",
                ).splitlines(),
            )
            src = MergedSource.__new__(MergedSource)
            src.root, src.env, src.deadline = blobless, env, time.monotonic() + 30
            patches = src.metadata_patches(base_sha, head_sha)

        for key in (
            (
                "renamed",
                "include/flashinfer/experimental/q.cuh",
                "csrc/experimental/q.cuh",
            ),
            ("modified", None, "scripts/run.sh"),
            ("added", None, "new/__init__.py"),
            ("removed", None, "old/__init__.py"),
        ):
            self.assertIn(key, patches)
        for path in ("flashinfer/rope.py", "data/w.bin"):
            self.assertFalse(any(k[2] == path for k in patches), path)
        self.assertIn(
            "github.get_metadata_patches.side_effect = with_source.metadata_patches",
            (ROOT / "scripts/infra/pr_checks/replay_ai_scope.py").read_text(),
        )


if __name__ == "__main__":
    unittest.main()
