"""CPU-only tests for the bot-response merge gate; never execute PR code."""

import contextlib
import copy
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/infra/pr_checks"))
sys.path.insert(0, str(ROOT / "tests/infra/test_sharding"))
import check_bot_run_request as gate
import test_ai_test_scope as fixtures
from test_ai_test_scope import target


def comment(body, bot=False, ident=1):
    return {
        "id": ident,
        "body": body,
        "user": {
            "login": "flashinfer-bot" if bot else "contributor",
            "id": 236526959 if bot else 12,
        },
        "html_url": f"https://github.com/flashinfer-ai/flashinfer/pull/42#issuecomment-{ident}",
    }


ACK = "Internal MR [!3051](https://ci.example.invalid/flashinfer/-/merge_requests/3051) has been created, and the CI pipeline [#84885886](https://ci.example.invalid/flashinfer-ci/-/pipelines/84885886) is currently running."
ADVICE = "**AI found no pytest-applicable behavior change** (PR head `3ac003a01b20`):\n\nNo CI pipeline was started. Choose test paths with `/bot run tests/<dir-or-file>`."


def analysis(kind="gpu_required", targets=None):
    return {
        "classification": kind,
        "reason": "Changed backend dispatch"
        if kind == "gpu_required"
        else "Pure CPU helper",
        "evidence_paths": ["flashinfer/rope.py"],
        "case_gap": "No corresponding case selected",
        "targets": targets or [],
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


class ImpactTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.PytestTargetSelectorTests()
        self.fixture.setUp()

    def select(self, impact, outcome="needs_maintainer", targets=None):
        f = self.fixture
        f.inference.outputs[1] = {
            "outcome": outcome,
            "targets": targets or [],
            "reason": "No corresponding case found",
            "gpu_impact": impact,
        }
        return f.selector.select(fixtures.PR, include_gpu_impact=True)

    def test_gpu_independence_prompt_and_schema_validation(self):
        res = self.select(analysis(), "selected", [target()])
        self.assertEqual(
            ("gpu_required", 1), (res.gpu_impact["classification"], len(res.paths))
        )
        prompt = " ".join(self.fixture.inference.calls[1][1].split())
        for phrase in (
            "CUDA compilation can run entirely on the host",
            "a CPU runner does not justify an exemption",
            "Never use one inspected file to mask another unverified",
        ):
            self.assertIn(phrase, prompt)

        for bad in (
            {},
            {**analysis(), "evidence_paths": ["invented.py"]},
            {**analysis(), "classification": "safe"},
        ):
            self.setUp()
            with self.assertRaises(gate.TargetSelectionError):
                self.select(bad)

    def test_exemptions_require_inspected_diff_or_added_body_for_all_non_exempt_files(
        self,
    ):
        # Single file with missing patch fails closed; added file uses full source body.
        self.fixture.github.get_pr_files.return_value[0]["patch"] = None
        self.assertEqual(
            "unknown", self.select(analysis("cpu_only")).gpu_impact["classification"]
        )

        self.setUp()
        self.fixture.github.get_pr_files.return_value[0].update(
            status="added", patch=None
        )
        added = self.select(analysis("experimental_only"))
        self.assertEqual("experimental_only", added.gpu_impact["classification"])
        self.assertIn(
            "flashinfer/rope.py", self.fixture.inference.calls[0][0]["source_files"]
        )

        # One inspected file cannot mask another unverified file; both inspected passes.
        self.setUp()
        files = [
            {
                "filename": "flashinfer/q.py",
                "status": "modified",
                "patch": "+# cpu fallback",
            },
            {"filename": "tests/test_q.py", "status": "modified", "patch": None},
        ]
        self.fixture.github.get_pr_files.return_value = copy.deepcopy(files)
        masked = self.select(
            {**analysis("cpu_only"), "evidence_paths": ["flashinfer/q.py"]}
        )
        self.assertEqual("unknown", masked.gpu_impact["classification"])
        self.assertIn("tests/test_q.py", masked.gpu_impact["reason"])

        self.setUp()
        files[1]["patch"] = "+def test_cpu(): ..."
        self.fixture.github.get_pr_files.return_value = files
        ok = self.select(
            {
                **analysis("cpu_only"),
                "evidence_paths": ["flashinfer/q.py", "tests/test_q.py"],
            }
        )
        self.assertEqual("cpu_only", ok.gpu_impact["classification"])

    def test_zero_content_renames_use_metadata_patches_and_fail_closed_when_missing(
        self,
    ):
        from bot_run_rules import classify_deterministic

        changed = [
            {
                "filename": "csrc/experimental/res/q.cu",
                "previous_filename": "csrc/res_q.cu",
                "status": "renamed",
                "patch": '-#include "old.cuh"\n+#include "q.cuh"',
            },
            {
                "filename": "csrc/experimental/res/q.cuh",
                "previous_filename": "include/flashinfer/experimental/res/q.cuh",
                "status": "renamed",
                "patch": None,
            },
        ]
        self.assertIsNone(classify_deterministic(changed, len(changed)))
        meta = {
            (
                "renamed",
                "include/flashinfer/experimental/res/q.cuh",
                "csrc/experimental/res/q.cuh",
            ): "rename from include/flashinfer/experimental/res/q.cuh\nrename to csrc/experimental/res/q.cuh\n(no content changes)"
        }
        self.fixture.github.get_pr_files.return_value = copy.deepcopy(changed)
        self.fixture.github.get_metadata_patches.return_value = meta
        ok = self.select(
            {
                **analysis("experimental_only"),
                "evidence_paths": [
                    "csrc/experimental/res/q.cu",
                    "csrc/experimental/res/q.cuh",
                ],
            }
        )
        self.assertEqual("experimental_only", ok.gpu_impact["classification"])
        self.assertNotIn("missing_patch_paths", ok.gpu_impact)

        self.setUp()
        self.fixture.github.get_pr_files.return_value = copy.deepcopy(changed)
        self.fixture.github.get_metadata_patches.return_value = {}
        bad = self.select(
            {
                **analysis("experimental_only"),
                "evidence_paths": ["csrc/experimental/res/q.cu"],
            }
        )
        self.assertEqual("unknown", bad.gpu_impact["classification"])

    def test_optional_evidence_degradation_and_added_gpu_test(self):
        # Invalid target dropped with warning; impact preserved even when no target survives.
        res = self.select(
            analysis(), "selected", [target("tests/missing.py"), target()]
        )
        self.assertEqual(
            ([target()["path"]], "gpu_required"),
            (res.paths, res.gpu_impact["classification"]),
        )
        self.assertTrue(res.gpu_impact["evidence_warnings"])

        # Unavailable CI file or unreadable supplemental blob still classifies with warnings.
        self.setUp()
        self.fixture.selector.read_ci_file = Mock(side_effect=FileNotFoundError)
        self.assertEqual(
            "gpu_required", self.select(analysis()).gpu_impact["classification"]
        )

        self.setUp()
        f = self.fixture
        f.github.get_repository_tree.return_value["tree"].append(
            {"path": "scripts/r.sh", "sha": "bad", "mode": "100644", "type": "blob"}
        )
        prev = f.github.get_repository_blob.side_effect
        f.github.get_repository_blob.side_effect = (
            lambda r, s, lim: (_ for _ in ()).throw(ValueError("no blob"))
            if s == "bad"
            else prev(r, s, lim)
        )
        f.inference.outputs[0] = {"read_paths": ["scripts/r.sh"]}
        res = self.select(analysis())
        self.assertEqual("gpu_required", res.gpu_impact["classification"])
        self.assertEqual(
            "file could not be read",
            f.inference.calls[1][0]["unavailable_evidence"]["scripts/r.sh"],
        )

        # Added GPU test is inspected before model request.
        self.setUp()
        f = self.fixture
        p = "tests/new/test_gpu.py"
        f.github.get_repository_tree.return_value["tree"].append(
            {"path": p, "sha": "new-test", "mode": "100644", "type": "blob"}
        )
        prev = f.github.get_repository_blob.side_effect
        f.github.get_repository_blob.side_effect = (
            lambda r, s, lim: "def test_cuda():\n    launch()\n"
            if s == "new-test"
            else prev(r, s, lim)
        )
        f.github.get_pr_files.return_value.append(
            {"filename": p, "status": "added", "patch": "+launch()"}
        )
        res = self.select({**analysis(), "evidence_paths": [p]})
        self.assertIn(p, f.inference.calls[0][0]["source_files"])
        self.assertEqual("gpu_required", res.gpu_impact["classification"])


class DeterministicRuleTests(unittest.TestCase):
    @staticmethod
    def _mod(*paths):
        return [{"filename": p, "status": "modified"} for p in paths]

    @staticmethod
    def _rename(old, new):
        return {"filename": new, "previous_filename": old, "status": "renamed"}

    def test_exempt_stable_cuda_and_llm_routing(self):
        from bot_run_rules import classify_deterministic
        from gpu_impact import is_non_exempt_item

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
            self._mod("csrc/experimental/foo.cu"),
            self._mod("include/flashinfer/experimental/foo.cuh"),
            [self._rename("csrc/foo.cu", "csrc/experimental/foo.cu")],
            [
                self._rename(
                    "flashinfer/backend.py", "flashinfer/experimental/backend.py"
                )
            ],
        ):
            self.assertIsNone(classify_deterministic(ambiguous, len(ambiguous)))

        self.assertFalse(is_non_exempt_item({"filename": "benchmarks/b.py"}))
        self.assertFalse(is_non_exempt_item({"filename": "tests/cpu/t.py"}))
        self.assertTrue(
            is_non_exempt_item(self._rename("flashinfer/rope.py", "docs/g.md"))
        )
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

    def test_status_lifecycle_cli_exit_codes_and_redaction(self):
        # Single status gate links to run summary; docs fast-path never invokes LLM or check-runs.
        with patch.object(
            gate, "PytestTargetSelector", side_effect=AssertionError("no LLM")
        ):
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
            patch.dict(os.environ, {"INFERENCE_API_KEY": secret}),
            patch.object(gate, "analyze_gpu_impact", return_value=impact),
            contextlib.redirect_stdout(out),
        ):
            gate.run_pr(self.client, 42)
        self.assertNotIn(secret, out.getvalue())
        self.assertNotIn("\n::error::", out.getvalue())
        c = gate.Client("upstream/flashinfer")
        c.request = Mock()
        c.set_status(self.pr, "failure", "x" * 200, "https://example/run")
        self.assertEqual(140, len(c.request.call_args.args[2]["description"]))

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
        ):
            self.setUp()
            getattr(self.client, attr).side_effect = val
            res = gate.run_pr(self.client, 42)
            self.assertEqual(("error", "evidence_error"), (res.conclusion, res.reason))
            self.assertEqual("error", self.publisher.request.call_args.args[2]["state"])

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

    def test_pinned_pr_source_snapshot_isolation(self):
        changed = [{"filename": "flashinfer/rope.py", "status": "modified"}]
        pinned = gate.PinnedPRSource(self.client, self.pr, "b" * 40, changed)

        # Underlying live base changes do not leak into the pinned base snapshot.
        self.client.get_current_base_sha.return_value = "d" * 40
        self.assertEqual("b" * 40, pinned.get_current_base_sha(self.pr))

        # Mutating caller-supplied or returned file lists cannot corrupt internal state.
        changed[0]["filename"] = "mutated.py"
        changed.append({"filename": "extra.py", "status": "added"})
        returned = pinned.get_pr_files(42)
        returned[0]["filename"] = "other.py"
        returned.append({"filename": "more.py", "status": "added"})
        self.assertEqual(
            [{"filename": "flashinfer/rope.py", "status": "modified"}],
            pinned.get_pr_files(42),
        )
        with self.assertRaises(gate.TargetSelectionError):
            pinned.get_pr_files(99)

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

    def test_workflow_contract_and_inline_fallback_pagination(self):
        trigger = (ROOT / ".github/workflows/bot-run-request-trigger.yml").read_text()
        source = (ROOT / ".github/workflows/bot-run-request-check.yml").read_text()
        self.assertIn("permissions: {}", trigger)
        self.assertNotIn("pull_request_target:", trigger)
        self.assertNotIn("actions/checkout@", trigger)
        for req in (
            "workflow_run:",
            "workflow_dispatch:",
            "ref: ${{ github.event.repository.default_branch }}",
            "github.event.comment.user.id == 236526959",
            "<!-- flashinfer-bot:ci-bot-commands-note -->",
            '--head-sha "$HEAD_SHA"',
            '--event-name "$EVENT_NAME"',
            '--comment-action "$COMMENT_ACTION"',
            "(failure() || cancelled()) && steps.publish.outcome != 'success'",
        ):
            self.assertIn(req, source)
        for bad in (
            "pull_request_target:",
            "checks: write",
            "owner: headOwner",
            "contains(github.event.comment.body, '/bot')",
        ):
            self.assertNotIn(bad, source)

        script = textwrap.dedent(
            re.search(
                r"python3 - <<'PYTHON'\n(.*?)\n[ \t]+PYTHON", source, re.DOTALL
            ).group(1)
        )
        h = "a" * 40
        pr_state = {"state": "open", "head": {"sha": h}, "base": {"ref": "main"}}
        bot = {"login": "github-actions[bot]"}
        statuses = [
            {
                "id": 10,
                "context": "Bot Run Request Check",
                "state": "success",
                "creator": bot,
            }
        ] + [
            {"id": 11 + i, "context": f"ci/o-{i}", "state": "success", "creator": bot}
            for i in range(105)
        ]
        nid = [200]

        def fake_open(req, timeout=60):
            parsed = urlparse(req.full_url)
            if req.get_method() == "GET" and parsed.path.endswith("/pulls/42"):
                return io.BytesIO(json.dumps(pr_state).encode())
            if req.get_method() == "GET":
                page = int(parse_qs(parsed.query).get("page", ["1"])[0])
                ordered = list(reversed(statuses))
                return io.BytesIO(
                    json.dumps(ordered[(page - 1) * 100 : page * 100]).encode()
                )
            statuses.append(
                {"id": nid[0], "creator": bot, **json.loads(req.data.decode())}
            )
            nid[0] += 1
            return io.BytesIO(b"{}")

        def run(**extra):
            env = {
                "GH_TOKEN": "t",
                "GITHUB_API_URL": "https://api.example",
                "GITHUB_SERVER_URL": "https://github.com",
                "GITHUB_REPOSITORY": "org/repo",
                "GITHUB_RUN_ID": "7",
                "PR_NUMBER": "42",
                "BOT_GATE_STATE": "error",
                "BOT_GATE_DESCRIPTION": "failed",
                **extra,
            }
            with (
                patch.dict(os.environ, env),
                patch("urllib.request.urlopen", side_effect=fake_open),
            ):
                exec(compile(script, "<bot-inline>", "exec"), {})

        def add_status(st, ctx="Bot Run Request Check"):
            statuses.append({"id": nid[0], "context": ctx, "state": st, "creator": bot})
            nid[0] += 1

        latest = lambda: [
            s for s in statuses if s["context"] == "Bot Run Request Check"
        ][-1]["state"]
        before = len(statuses)
        run(HEAD_SHA="", EVENT_NAME="issue_comment", COMMENT_ACTION="created")
        self.assertEqual(("success", before), (latest(), len(statuses)))
        run(HEAD_SHA="", EVENT_NAME="issue_comment", COMMENT_ACTION="deleted")
        self.assertEqual("error", latest())
        add_status("pending")
        run(HEAD_SHA="", EVENT_NAME="issue_comment", COMMENT_ACTION="created")
        self.assertEqual("error", latest())
        add_status("success")
        run(HEAD_SHA=h, EVENT_NAME="workflow_run", COMMENT_ACTION="")
        self.assertEqual("error", latest())


class RetryAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.PytestTargetSelectorTests()
        self.fixture.setUp()
        self.fixture.github.deadline = time.monotonic() + 540

    def run_outputs(self, outputs):
        class Model(fixtures.FakeInference):
            reasoning_effort = None

            def __init__(self):
                super().__init__(outputs)
                self.efforts = []

            def complete(self, context, task):
                self.efforts.append(self.reasoning_effort)
                val = super().complete(context, task)
                if isinstance(val, Exception):
                    raise val
                return val

        model = Model()
        return gate.analyze_gpu_impact(
            self.fixture.github, fixtures.PR, self.fixture.read_ci, model
        ), model

    @staticmethod
    def sel(kind):
        return {
            "outcome": "needs_maintainer",
            "targets": [],
            "reason": "Advice",
            "gpu_impact": analysis(kind),
        }

    def test_retry_policy_and_evidence_cache(self):
        from ai_test_scope import EVIDENCE_PROMPT

        # Known cpu/gpu does not retry; failed final request retries minimal with cached evidence.
        impact, model = self.run_outputs([{"read_paths": []}, self.sel("cpu_only")])
        self.assertEqual(
            ("cpu_only", [None, None]), (impact["classification"], model.efforts)
        )

        impact, model = self.run_outputs(
            [
                {"read_paths": []},
                gate.TargetSelectionError("bad json"),
                self.sel("gpu_required"),
            ]
        )
        self.assertEqual(
            ("gpu_required", [None, None, "minimal"]),
            (impact["classification"], model.efforts),
        )
        self.assertEqual(model.calls[1][0], model.calls[2][0])

        # Unknown retries once then fails closed; auth service error fails fast as state=error (distinct from gpu_required).
        impact, _ = self.run_outputs(
            [{"read_paths": []}, self.sel("unknown"), self.sel("unknown")]
        )
        self.assertEqual(
            ("unknown", 2), (impact["classification"], len(impact["analysis_attempts"]))
        )
        auth_err = gate.InferenceServiceError("403", category="auth", status_code=403)
        impact, model = self.run_outputs([auth_err])
        self.assertEqual([None], model.efforts)
        verdict = gate.evaluate_impact([], lambda: impact)
        self.assertEqual(
            ("error", "service_error"), (verdict.conclusion, verdict.reason)
        )
        self.assertIn("HTTP 403", verdict.title)
        svc_err = gate.InferenceServiceError(
            "502", category="service_unavailable", status_code=502
        )
        verdict502 = gate.evaluate_impact([], Mock(side_effect=svc_err))
        self.assertEqual(
            ("error", "service_error"), (verdict502.conclusion, verdict502.reason)
        )
        self.assertIn("HTTP 502", verdict502.title)
        wrapped = gate.RetryingImpactInference(
            fixtures.FakeInference(
                [
                    {"read_paths": ["a.py"]},
                    self.sel("gpu_required"),
                    {"read_paths": ["b.py"]},
                ]
            )
        )
        wrapped.complete({"head": "1"}, EVIDENCE_PROMPT)
        wrapped.complete({"head": "1"}, "selection")
        wrapped.retry = True
        self.assertEqual(
            {"read_paths": ["b.py"]}, wrapped.complete({"head": "2"}, EVIDENCE_PROMPT)
        )

    def test_validate_impact_evidence_rules(self):
        from gpu_impact import validate_impact

        base_ctx = lambda files, src=None, omit=0: {
            "source_files": src or {},
            "changed_files": files,
            "ci_files": {},
            "unavailable_evidence": {},
            "omitted_evidence": {"changed_files": omit},
        }
        ev = lambda kind: {**analysis(kind), "evidence_paths": ["u.py"]}
        # Modified without patch -> unknown; added with full source -> allowed unless changed_files omitted.
        mod = validate_impact(
            ev("cpu_only"),
            base_ctx([{"filename": "u.py", "status": "modified"}], {"u.py": "x"}),
        )
        self.assertEqual(
            ("unknown", ["u.py"]), (mod["classification"], mod["missing_patch_paths"])
        )
        added = validate_impact(
            ev("cpu_only"),
            base_ctx(
                [{"filename": "u.py", "status": "added", "patch_omitted": True}],
                {"u.py": "x"},
            ),
        )
        self.assertEqual("cpu_only", added["classification"])
        self.assertNotIn("filename_only_evidence", added)
        omitted = validate_impact(
            ev("cpu_only"),
            base_ctx([{"filename": "u.py", "status": "added"}], {"u.py": "x"}, omit=1),
        )
        self.assertEqual("unknown", omitted["classification"])

        # Filename-only blocks exemption but still allows fail-closed gpu_required.
        ctx = base_ctx([{"filename": "u.py", "patch_omitted": True}])
        self.assertEqual(
            "unknown", validate_impact(ev("cpu_only"), ctx)["classification"]
        )
        self.assertEqual(
            "gpu_required", validate_impact(ev("gpu_required"), ctx)["classification"]
        )

        # Missing patch note bounded to 30 of 100.
        big = validate_impact(
            ev("gpu_required"),
            base_ctx([{"filename": f"u_{i}.py"} for i in range(100)], {"u.py": "x"}),
        )
        self.assertEqual(
            (30, 100), (len(big["missing_patch_paths"]), big["missing_patch_count"])
        )


if __name__ == "__main__":
    unittest.main()
