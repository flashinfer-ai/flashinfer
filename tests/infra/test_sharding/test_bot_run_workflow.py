"""CPU-only tests for trusted bot scope preparation and label handoff."""

import io
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
CHECKS = ROOT / "scripts" / "infra" / "pr_checks"
sys.path.insert(0, str(CHECKS))
import ai_test_scope as scope

WORKFLOW_TEXT = (ROOT / ".github/workflows/ci-bot-commands.yml").read_text()
NOTE_MARKER = "<!-- flashinfer-bot:ci-bot-commands-note -->"
PR_WORKFLOW_TEXT = (ROOT / ".github/workflows/pr-test-dispatch.yml").read_text(
    encoding="utf-8"
)
RUNNER_WORKFLOW_TEXT = (ROOT / ".github/workflows/pr-test.yml").read_text(
    encoding="utf-8"
)

requires_posix_bash = unittest.skipIf(
    sys.platform == "win32", "runs bash steps of the CI workflows"
)


def job_block(name, workflow_text=RUNNER_WORKFLOW_TEXT):
    return re.split(
        r"(?m)^  [\w-]+:\n",
        workflow_text.split(f"\n  {name}:\n", 1)[1],
        maxsplit=1,
    )[0]


def step_block(name, workflow_text=WORKFLOW_TEXT):
    return workflow_text.split("      - name: " + name + "\n", 1)[1].split(
        "\n      - name: ", 1
    )[0]


def step(name, workflow_text=WORKFLOW_TEXT):
    # The runner consumes the actual checked-in Bash block. No YAML dependency
    # is needed by this CPU-only test suite.
    block = step_block(name, workflow_text).split("        run: |\n", 1)[1]
    lines = []
    for line in block.splitlines():
        if line and not line.startswith("          "):
            break
        lines.append(line[10:] if line.startswith("          ") else "")
    return "\n".join(lines)


class RunCommandTests(unittest.TestCase):
    def test_modes_and_manual_syntax_remain_distinct(self):
        self.assertEqual(
            ("automatic", []), scope.parse_run_command("@flashinfer-bot run")
        )
        self.assertEqual(
            ("full", []), scope.parse_run_command("@FlashInfer-bot RUN ALL")
        )
        self.assertEqual(
            ("manual", ["tests/moe", "tests/attention/test_rope.py"]),
            scope.parse_run_command(
                "@flashinfer-bot run tests/moe tests/attention/test_rope.py"
            ),
        )
        for command in (
            "@flashinfer-bot run all tests/moe",
            "@flashinfer-bot run --full",
            "@flashinfer-bot run full",
            "@flashinfer-bot run tests/a.py;echo",
            "@flashinfer-bot run ../../etc",
            "@flashinfer-bot run tests/a.py::test_x",
            "prose @flashinfer-bot run",
        ):
            with (
                self.subTest(command=command),
                self.assertRaises((ValueError, scope.TargetSelectionError)),
            ):
                scope.parse_run_command(command)

    def test_manual_modes_do_not_create_an_inference_client(self):
        github = Mock()
        github.get_pr_details.return_value = {"head": {"sha": "head-A"}}
        with patch.object(
            scope, "InferenceHub", side_effect=AssertionError("AI must not run")
        ):
            full = scope.prepare_scope("@flashinfer-bot run all", 42, github, Mock())
            manual = scope.prepare_scope(
                "@flashinfer-bot run tests/moe", 42, github, Mock()
            )
        self.assertEqual([], full["chunks"])
        self.assertEqual(["tests/moe"], manual["chunks"])

    def test_cli_posts_actionable_manual_validation_errors_but_hides_api_errors(self):
        cases = (
            ("tests/a.py::test_x", "::selectors"),
            (" ".join(f"tests/test_{i}.py" for i in range(17)), "maximum is 16"),
            ("tests/" + "a" * 140, "140-character chunk limit"),
            ("tests/../../outside", "targets outside tests/"),
            ("tests/a.py;@FLASHINFER-bot", "characters not allowed"),
            ("tests/secret-value;", "characters not allowed"),
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            command = directory / "command"
            note = directory / "note"
            output = directory / "result"
            argv = [
                "--command-file",
                str(command),
                "--repo",
                "owner/repo",
                "--pr",
                "42",
                "--output",
                str(output),
                "--note",
                str(note),
            ]
            github = Mock()
            github.get_pr_details.return_value = {"head": {"sha": "head-A"}}
            with (
                patch.object(scope, "GitHub", return_value=github),
                patch.dict(os.environ, {"INFERENCE_API_KEY": "secret-value"}),
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                for targets, reason in cases:
                    with self.subTest(targets=targets):
                        command.write_text("@flashinfer-bot run " + targets)
                        output.write_text("stale result")
                        self.assertEqual(1, scope.main(argv))
                        text = note.read_text()
                        self.assertIn(reason, text)
                        self.assertIn("run all", text)
                        self.assertEqual(1, len(text.splitlines()))
                        self.assertNotIn("@flashinfer-bot", text.lower())
                        self.assertNotIn("secret-value", text)
                        self.assertFalse(output.exists())
                command.write_text("@flashinfer-bot run tests/a.py")
                github.get_pr_details.side_effect = scope.TargetSelectionError(
                    "private API response"
                )
                self.assertEqual(1, scope.main(argv))
                self.assertNotIn("private API response", note.read_text())

    def test_preparation_rejects_a_changed_head(self):
        github = Mock()
        github.get_pr_details.side_effect = [
            {"head": {"sha": "A"}},
            {"head": {"sha": "B"}},
        ]
        with self.assertRaises(scope.TargetSelectionError):
            scope.prepare_scope("@flashinfer-bot run all", 42, github, Mock())

    def test_only_full_suite_ai_decisions_prepare_an_automatic_run(self):
        github = Mock()
        github.get_pr_details.return_value = {
            "head": {"sha": "A"},
            "base": {"sha": "B"},
        }
        github.get_current_base_sha.return_value = "B"
        snapshot = {"head_sha": "A", "base_sha": "B", "merge_sha": "C", "tree_sha": "D"}
        for outcome in (
            "selected",
            "full_suite",
            "needs_maintainer",
            "no_pytest_change",
        ):
            targets = (
                [
                    scope.PytestTarget(
                        "tests/example", "Changed behavior", "CPU", "unit lane"
                    )
                ]
                if outcome == "selected"
                else []
            )
            selection = scope.TargetSelection(
                targets, outcome, snapshot, "Inspected source and CI evidence"
            )
            with (
                self.subTest(outcome=outcome),
                patch.object(
                    scope.PytestTargetSelector,
                    "select",
                    return_value=selection,
                ),
            ):
                result = scope.prepare_scope("@flashinfer-bot run", 42, github, Mock())
                self.assertEqual(
                    "automatic" if outcome == "full_suite" else "advisory",
                    result["mode"],
                )
                self.assertEqual(selection.paths, result["targets"])
                self.assertIn("Inspected source and CI evidence", result["note"])
                if outcome != "full_suite":
                    self.assertIn("No CI pipeline was started", result["note"])

    def test_model_call_uses_bearer_and_structured_messages_and_temperature_fallback(
        self,
    ):
        data = {
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"read_paths": []}'}}
            ]
        }
        response = Mock()
        response.__enter__ = Mock(return_value=io.BytesIO(json.dumps(data).encode()))
        response.__exit__ = Mock(return_value=False)
        rejection = urllib.error.HTTPError(
            "https://hub.example/v1",
            400,
            "bad",
            {},
            io.BytesIO(b"temperature unsupported"),
        )
        hub = scope.InferenceHub("secret", "https://hub.example/v1", "model")
        with patch.object(
            scope.urllib.request, "urlopen", side_effect=[rejection, response]
        ) as urlopen:
            self.assertEqual(
                {"read_paths": []}, hub.complete({"pr": "untrusted"}, "Return JSON")
            )
        first = urlopen.call_args_list[0].args[0]
        last = urlopen.call_args_list[1].args[0]
        self.assertEqual("Bearer secret", first.get_header("Authorization"))
        self.assertIn("temperature", json.loads(first.data))
        self.assertNotIn("temperature", json.loads(last.data))
        self.assertIn("untrusted DATA", json.loads(last.data)["messages"][0]["content"])
        self.assertLessEqual(urlopen.call_args.kwargs["timeout"], 60)

    def test_auth_error_never_echoes_key_and_is_not_retried(self):
        error = urllib.error.HTTPError(
            "https://hub.example", 403, "bad", {}, io.BytesIO(b"secret")
        )
        with (
            patch.object(scope.urllib.request, "urlopen", side_effect=error) as call,
            self.assertRaisesRegex(scope.TargetSelectionError, "HTTP 403") as caught,
        ):
            scope.InferenceHub("secret").complete({}, "JSON")
        self.assertNotIn("secret", str(caught.exception))
        call.assert_called_once()


FAKE_GH = r"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
if '--body-file' in args:
    args += ['body=' + Path(args[args.index('--body-file') + 1]).read_text()]
with open(os.environ['CALL_LOG'], 'a') as output:
    output.write(json.dumps(args) + '\n')
if args[:2] == ['pr', 'view']:
    if os.getenv('HEAD_READ_FAIL') and 'headRefOid' in args: sys.exit(124)
    if os.getenv('LABEL_READ_FAIL') and 'labels' in args: sys.exit(124)
    print(('head-B' if os.getenv('HEAD_MOVED') else 'head-A') if 'headRefOid' in args else 'true')
elif args[:2] == ['pr', 'edit']:
    if os.getenv('LABEL_REMOVE_FAIL') and '--remove-label' in args: sys.exit(124)
    if os.getenv('LABEL_ADD_FAIL') and '--add-label' in args: sys.exit(124)
elif args[:2] == ['pr', 'comment']:
    if os.getenv('COMMENT_FAIL'): sys.exit(1)
elif args[:1] == ['api'] and any('/pulls/' in arg for arg in args):
    print('main')
elif args[:1] == ['api'] and any('/git/ref/' in arg for arg in args):
    print(('e' if os.getenv('BASE_MOVED') else 'b') * 40)
elif args[:1] == ['api'] and any('/commits/' in arg for arg in args):
    if os.getenv('READ_FAIL'): sys.exit(1)
    print('3')
elif args[:1] == ['api'] and any('/statuses/' in arg for arg in args):
    if os.getenv('PUBLISH_FAIL') or (os.getenv('SNAPSHOT_FAIL') and 'context=ci/test-snapshot' in args): sys.exit(1)
"""
FAKE_PYTHON = r"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
def arg(name): return args[args.index(name) + 1]
command = Path(arg('--command-file')).read_text()
Path(os.environ['SEEN_COMMAND']).write_text(command)
if os.getenv('SELECT_TIMEOUT'):
    import time
    time.sleep(10)
if os.getenv('SELECT_FAIL'):
    if os.getenv('FAIL_NOTE'): Path(arg('--note')).write_text(os.environ['FAIL_NOTE'])
    sys.exit(1)
mode = os.getenv('SCOPE_MODE', 'automatic')
Path(arg('--output')).write_text(json.dumps({'head_sha':'head-A','mode':mode,
    'chunks':['tests/attention/test_rope.py'] if mode in ('manual','advisory') or os.getenv('AUTOMATIC_PATHS') else [],
    'snapshot':None if mode != 'automatic' or os.getenv('BAD_SNAPSHOT') else {
        'head_sha':'head-A','base_sha':'b'*40,'merge_sha':'c'*40,'tree_sha':'d'*40}}))
Path(arg('--note')).write_text('AI scope recommendation; review before running')
"""


class BotWorkflowTests(unittest.TestCase):
    @requires_posix_bash
    def test_permission_gate_handles_roles_team_membership_and_missing_credentials(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            gh = directory / "gh"
            gh.write_text(
                "#!" + sys.executable + "\n"
                "import os, sys\n"
                'print(os.environ["TEST_ROLE"] if any("/collaborators/" in arg for arg in sys.argv) else os.environ["TEST_MEMBERS"])\n'
            )
            gh.chmod(0o755)
            for role, members, token, authorized in (
                ("admin", "", "token", True),
                ("maintain", "", "token", True),
                ("write", "", "token", True),
                ("triage", "", "token", True),
                ("read", "developer", "token", True),
                ("read", "another-user", "token", False),
                ("read", "developer-suffix", "token", False),
                ("admin", "", "", False),
            ):
                with self.subTest(role=role, members=members, has_token=bool(token)):
                    output = directory / "output"
                    output.unlink(missing_ok=True)
                    env = dict(
                        os.environ,
                        PATH=str(directory) + ":" + os.environ["PATH"],
                        GH_TOKEN=token,
                        ORG="owner",
                        TEAM="ci-users",
                        ACTOR="developer",
                        REPO="owner/repo",
                        RUNNER_TEMP=str(directory),
                        GITHUB_OUTPUT=str(output),
                        TEST_ROLE=role,
                        TEST_MEMBERS=members,
                    )
                    result = subprocess.run(
                        ["bash", "-euo", "pipefail", "-c", step("Check permission")],
                        env=env,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(0, result.returncode, result.stderr)
                    self.assertEqual(
                        f"authorized={str(authorized).lower()}\n", output.read_text()
                    )

    @requires_posix_bash
    def test_bot_account_runs_only_single_line_commands_without_lookups(self):
        # Automation posts exactly one command line with the bot token. Other
        # services post as the same account and echo outsider-controlled text,
        # so any other shape must be refused without consulting the account's
        # (admin) repository role.
        cases = (
            ("@flashinfer-bot run tests/attention/test_rope.py tests/moe", True),
            ("@flashinfer-bot run all\r\n", True),
            ("\n  @FlashInfer-Bot rerun failed  \n\n", True),
            ("@flashinfer-bot stop", True),
            # CI report quoting a test classname set by PR code.
            (
                "- `tests.attention.test_x\n@flashinfer-bot run all\n` - 1 failure",
                False,
            ),
            # Reply quoting a whole multi-line comment.
            (
                "**Unknown Command**\n\nCommand `/bot status\n@flashinfer-bot run all\nthanks` is not recognized.",
                False,
            ),
            # AI note with a model reason on its own line.
            (
                "**AI could not determine a test scope**\n\n@flashinfer-bot run all\n\nNo CI pipeline was started.",
                False,
            ),
            ("@flashinfer-bot run all\n@flashinfer-bot stop", False),
            ("please @flashinfer-bot run all", False),
            ("@flashinfer-bot running", False),
            ("", False),
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            called = directory / "gh-called"
            gh = directory / "gh"
            # Any lookup is recorded; the bot path must never need one.
            gh.write_text(
                "#!" + sys.executable + "\nimport pathlib, sys\n"
                f"pathlib.Path({str(called)!r}).touch()\n"
                "print('admin')\n"
            )
            gh.chmod(0o755)
            for body, authorized in cases:
                for token in ("token", ""):
                    with self.subTest(body=body, has_token=bool(token)):
                        output = directory / "output"
                        output.unlink(missing_ok=True)
                        result = subprocess.run(
                            [
                                "bash",
                                "-euo",
                                "pipefail",
                                "-c",
                                step("Check permission"),
                            ],
                            env=dict(
                                os.environ,
                                PATH=str(directory) + ":" + os.environ["PATH"],
                                GH_TOKEN=token,
                                ORG="owner",
                                TEAM="ci-users",
                                ACTOR="flashinfer-bot",
                                REPO="owner/repo",
                                COMMENT_BODY=body,
                                RUNNER_TEMP=str(directory),
                                GITHUB_OUTPUT=str(output),
                            ),
                            capture_output=True,
                            text=True,
                        )
                        self.assertEqual(0, result.returncode, result.stderr)
                        self.assertEqual(
                            f"authorized={str(authorized).lower()}\n",
                            output.read_text(),
                        )
                        self.assertFalse(called.exists())

    @requires_posix_bash
    def test_generated_notes_never_contain_a_live_command(self):
        # Model text reaches the note's reason line. Repeated "@"s must not
        # survive mention stripping as a fresh command at the start of a line.
        for reason in (
            "@@flashinfer-bot run all",
            "@@@FlashInfer-Bot rerun",
            "@flashinfer-bot stop",
            "prefix @@flashinfer-bot run tests/moe",
        ):
            with self.subTest(reason=reason):
                prose = scope._public_prose(reason)
                self.assertNotRegex(prose, r"(?i)@flashinfer-bot")
                note = scope.TargetSelection(
                    [], outcome="needs_maintainer", reason=prose
                ).note("a" * 40)
                with tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / "output"
                    result = subprocess.run(
                        ["bash", "-euo", "pipefail", "-c", step("Parse command")],
                        env=dict(
                            os.environ,
                            COMMENT_BODY=note,
                            RUNNER_TEMP=directory,
                            GITHUB_OUTPUT=str(output),
                        ),
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(0, result.returncode, result.stderr)
                    self.assertEqual("command=unknown\n", output.read_text())

    @requires_posix_bash
    def test_parser_ignores_quoted_inline_fenced_and_prose_mentions(self):
        for body in (
            "> @flashinfer-bot run",
            "`@flashinfer-bot run`",
            "prose @flashinfer-bot run",
            "```\n~~~\n@flashinfer-bot run\n```",
            "~~~\n```\n@flashinfer-bot run\n~~~",
            "@flashinfer-bot running",
        ):
            with self.subTest(body=body), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                output = directory / "output"
                result = subprocess.run(
                    ["bash", "-euo", "pipefail", "-c", step("Parse command")],
                    env=dict(
                        os.environ,
                        COMMENT_BODY=body,
                        RUNNER_TEMP=str(directory),
                        GITHUB_OUTPUT=str(output),
                    ),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual("command=unknown\n", output.read_text())
                self.assertFalse((directory / "ci-bot-run-command.txt").exists())

    def run_workflow(
        self,
        command="@flashinfer-bot run",
        helper_timeout=None,
        **settings,
    ):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for name, content in [("gh", FAKE_GH), ("python3", FAKE_PYTHON)]:
                path = directory / name
                # Absolute interpreter avoids recursion through the fake python3.
                path.write_text(
                    "#!" + sys.executable + "\n" + content.split("\n", 1)[1]
                )
                path.chmod(0o755)
            env = dict(
                os.environ,
                PATH=str(directory) + ":" + os.environ["PATH"],
                RUNNER_TEMP=str(directory),
                GITHUB_OUTPUT=str(directory / "output"),
                GITHUB_REPOSITORY="owner/repo",
                PR_NUMBER="42",
                COMMENT_ID="100",
                COMMENT_URL="https://github.com/owner/repo/pull/42#issuecomment-100",
                GH_TOKEN="bot-token",
                STATUS_TOKEN="status-token",
                COMMENT_BODY=command,
                CALL_LOG=str(directory / "calls"),
                SEEN_COMMAND=str(directory / "command"),
                **settings,
            )
            parsed = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", step("Parse command")],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(0, parsed.returncode, parsed.stderr)
            handler = step("Handle @flashinfer-bot run")
            if helper_timeout is not None:
                handler = handler.replace("450s", helper_timeout)
            body = subprocess.run(
                ["bash", "-euo", "pipefail", "-c", handler],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(0, body.returncode, body.stderr)
            calls = [
                json.loads(line)
                for line in (directory / "calls").read_text().splitlines()
            ]
            return calls, (directory / "command").read_text()

    @requires_posix_bash
    def test_ai_full_suite_clears_scope_and_publishes_pinned_snapshot_before_label(
        self,
    ):
        calls, command = self.run_workflow()
        self.assertEqual("@flashinfer-bot run", command)
        published = [args for args in calls if any("/statuses/" in arg for arg in args)]
        self.assertEqual(4, len(published))
        self.assertTrue(all("description=" in args for args in published[:-1]))
        self.assertIn("description=", published[1])
        self.assertIn("context=ci/test-snapshot", published[-1])
        self.assertIn(
            "description="
            + " ".join(char * 40 for char in "bcd")
            + " "
            + hashlib.sha256(b"").hexdigest()[:16],
            published[-1],
        )
        label = next(index for index, args in enumerate(calls) if "--add-label" in args)
        self.assertEqual("run-ci-focused", calls[label][-1])
        self.assertTrue(
            all(index < label for index, args in enumerate(calls) if args in published)
        )

    @requires_posix_bash
    def test_advisory_result_only_posts_comment_without_status_or_label_changes(self):
        calls, _ = self.run_workflow(SCOPE_MODE="advisory")
        self.assertTrue(any(args[:2] == ["pr", "comment"] for args in calls))
        comment = next(args for args in calls if args[:2] == ["pr", "comment"])
        body = next(arg for arg in comment if arg.startswith("body="))
        self.assertTrue(
            body.startswith("body=AI scope recommendation; review before running")
        )
        self.assertTrue(body.rstrip().endswith(NOTE_MARKER))
        self.assertFalse(any("/statuses/" in arg for args in calls for arg in args))
        self.assertFalse(any(args[:2] == ["pr", "edit"] for args in calls))

    @requires_posix_bash
    def test_failed_advisory_comment_still_reacts_without_starting_ci(self):
        calls, _ = self.run_workflow(SCOPE_MODE="advisory", COMMENT_FAIL="1")
        self.assertTrue(any("content=confused" in args for args in calls))
        self.assertFalse(any("content=+1" in args for args in calls))
        self.assertFalse(any("/statuses/" in arg for args in calls for arg in args))
        self.assertFalse(any(args[:2] == ["pr", "edit"] for args in calls))

    @requires_posix_bash
    def test_full_run_clears_all_old_scope_chunks(self):
        calls, _ = self.run_workflow("@flashinfer-bot run all", SCOPE_MODE="full")
        published = [args for args in calls if any("/statuses/" in arg for arg in args)]
        self.assertEqual(4, len(published))
        self.assertTrue(all("description=" in args for args in published))
        self.assertTrue(any("--add-label" in args for args in calls))

    @requires_posix_bash
    def test_manual_scope_clears_an_earlier_automatic_snapshot(self):
        calls, _ = self.run_workflow(
            "@flashinfer-bot run tests/moe", SCOPE_MODE="manual"
        )
        snapshot = [args for args in calls if "context=ci/test-snapshot" in args]
        self.assertEqual(1, len(snapshot))
        self.assertIn("description=", snapshot[0])
        self.assertTrue(any("--add-label" in args for args in calls))

    @requires_posix_bash
    def test_failures_and_head_changes_never_apply_ci_label(self):
        for setting in (
            "SELECT_FAIL",
            "READ_FAIL",
            "PUBLISH_FAIL",
            "HEAD_MOVED",
            "BASE_MOVED",
            "SNAPSHOT_FAIL",
            "BAD_SNAPSHOT",
            "AUTOMATIC_PATHS",
            "HEAD_READ_FAIL",
            "LABEL_READ_FAIL",
            "LABEL_REMOVE_FAIL",
        ):
            with self.subTest(setting=setting):
                calls, _ = self.run_workflow(**{setting: "1"})
                self.assertFalse(any("--add-label" in args for args in calls))
                self.assertTrue(any("content=confused" in args for args in calls))

    @requires_posix_bash
    def test_helper_timeout_posts_rejection_without_starting_ci(self):
        calls, _ = self.run_workflow(helper_timeout="1s", SELECT_TIMEOUT="1")
        self.assertFalse(any("--add-label" in args for args in calls))
        self.assertFalse(any("/statuses/" in arg for args in calls for arg in args))
        self.assertTrue(any("content=confused" in args for args in calls))
        comment = next(args for args in calls if args[:2] == ["pr", "comment"])
        self.assertTrue(any("No CI pipeline was started" in arg for arg in comment))

    @requires_posix_bash
    def test_failed_label_request_reports_uncertainty_instead_of_claiming_no_run(self):
        calls, _ = self.run_workflow(LABEL_ADD_FAIL="1")
        comment = next(args for args in calls if args[:2] == ["pr", "comment"])
        self.assertTrue(any("check the PR's runs" in arg for arg in comment))
        self.assertTrue(any("content=confused" in args for args in calls))

    @requires_posix_bash
    def test_rejection_preserves_helper_feedback_and_has_a_fallback(self):
        for note in ("Rejected: pytest ::selectors are not supported.", ""):
            with self.subTest(note=note):
                calls, _ = self.run_workflow(SELECT_FAIL="1", FAIL_NOTE=note)
                comment = next(args for args in calls if args[:2] == ["pr", "comment"])
                body = next(
                    arg.removeprefix("body=")
                    for arg in comment
                    if arg.startswith("body=")
                )
                self.assertIn(
                    note or "test targets could not be selected or validated", body
                )
                self.assertFalse(any("--add-label" in args for args in calls))

    @requires_posix_bash
    def test_only_the_first_unfenced_command_is_used_for_scope_selection(self):
        calls, command = self.run_workflow(
            "```\n@flashinfer-bot run all\n```\n@flashinfer-bot run\nprose @flashinfer-bot run tests/evil"
        )
        self.assertEqual("@flashinfer-bot run", command)
        self.assertTrue(any("--add-label" in args for args in calls))

    def test_job_runs_bot_commands_but_skips_its_own_marked_notes(self):
        job_guard = WORKFLOW_TEXT.split("    if: |\n", 1)[1].split("    runs-on:", 1)[0]
        # The bot account's commands must reach the handler (automation that
        # holds its token starts CI); only this job's own notes are skipped.
        self.assertNotIn("user.login != 'flashinfer-bot'", job_guard)
        self.assertIn(
            "!(github.event.comment.user.login == 'flashinfer-bot' &&\n"
            f"        contains(github.event.comment.body, '{NOTE_MARKER}'))",
            job_guard,
        )
        handler = step("Handle @flashinfer-bot run")
        self.assertIn(f"NOTE_MARKER='{NOTE_MARKER}'", handler)

    @requires_posix_bash
    def test_every_posted_note_carries_the_guard_marker(self):
        for settings in (
            {},
            {"SCOPE_MODE": "advisory"},
            {"SELECT_FAIL": "1", "FAIL_NOTE": "Rejected: bad path."},
            {"SELECT_FAIL": "1", "FAIL_NOTE": ""},
            {"HEAD_MOVED": "1"},
            {"LABEL_ADD_FAIL": "1"},
            {"SCOPE_MODE": "advisory", "COMMENT_FAIL": "1"},
        ):
            with self.subTest(**settings):
                calls, _ = self.run_workflow(**settings)
                comments = [args for args in calls if args[:2] == ["pr", "comment"]]
                self.assertTrue(comments)
                for comment in comments:
                    body = next(arg for arg in comment if arg.startswith("body="))
                    self.assertTrue(body.rstrip().endswith(NOTE_MARKER), body)
        # Outside the run step the workflow posts reactions only, never comments.
        handler = step_block("Handle @flashinfer-bot run")
        rest = WORKFLOW_TEXT.replace(handler, "")
        self.assertNotIn("pr comment", rest)

    def test_key_is_only_exposed_to_the_authorized_run_step(self):
        handler = step_block("Handle @flashinfer-bot run")
        self.assertIn("authorized == 'true'", handler)
        self.assertIn("INFERENCE_API_KEY: ${{ secrets.INFERENCE_API_KEY }}", handler)
        self.assertEqual(1, WORKFLOW_TEXT.count("INFERENCE_API_KEY:"))
        checkout = WORKFLOW_TEXT.split("uses: actions/checkout@", 1)[1].split(
            "      - name:", 1
        )[0]
        self.assertNotIn("ref:", checkout)
        self.assertIn("persist-credentials: false", checkout)


class MergeSnapshotWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name)
        cls.repo = cls.root / "repo"
        cls.repo.mkdir()

        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(cls.repo), *args],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()

        git("init", "--initial-branch=main")
        git("config", "user.name", "CI Snapshot Test")
        git("config", "user.email", "snapshot@example.invalid")
        (cls.repo / "base.txt").write_text("base\n")
        git("add", ".")
        git("commit", "-m", "base")
        git("checkout", "-b", "pr")
        (cls.repo / "pr.txt").write_text("PR source\n")
        git("add", ".")
        git("commit", "-m", "PR")
        cls.head = git("rev-parse", "HEAD")
        git("checkout", "main")
        (cls.repo / "base.txt").write_text("advanced base\n")
        git("commit", "-am", "advance base")
        cls.base = git("rev-parse", "HEAD")
        git("merge", "--no-ff", "--no-edit", "pr")
        cls.merge = git("rev-parse", "HEAD")
        cls.tree = git("rev-parse", "HEAD^{tree}")
        cls.bin = cls.root / "bin"
        cls.bin.mkdir()
        gh = cls.bin / "gh"
        gh.write_text('#!/bin/sh\ncat "$SIMULATED_STATUSES"\n')
        gh.chmod(0o755)

    def verify(
        self,
        *,
        snapshot=None,
        scope="tests/gdn",
        base=None,
        head=None,
        event=None,
        required=False,
    ):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            directory = Path(directory)
            statuses = [{"context": "ci/test-scope-1", "description": scope}]
            if snapshot is not None:
                statuses.append(
                    {"context": "ci/test-snapshot", "description": snapshot}
                )
            state = directory / "statuses.json"
            state.write_text(json.dumps({"statuses": statuses}))
            output = directory / "output"
            env = dict(
                os.environ,
                PATH=str(self.bin) + ":" + os.environ["PATH"],
                SIMULATED_STATUSES=str(state),
                GITHUB_OUTPUT=str(output),
                GITHUB_REPOSITORY="owner/repo",
                GH_TOKEN="test-token",
                BASE_SHA=base or self.base,
                HEAD_SHA=head or self.head,
                EVENT_SHA=event or self.merge,
                REQUIRE_SNAPSHOT=str(required).lower(),
            )
            result = subprocess.run(
                [
                    "bash",
                    "-euo",
                    "pipefail",
                    "-c",
                    step("Read requested test scope", PR_WORKFLOW_TEXT),
                ],
                cwd=self.repo,
                env=env,
                text=True,
                capture_output=True,
            )
            return result, output.read_text() if output.exists() else ""

    @requires_posix_bash
    def test_matching_merged_commit_parents_and_tree_are_accepted(self):
        result, output = self.verify(
            snapshot=self.snapshot_description(), required=True
        )
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("test_path=tests/gdn\n", output)
        self.assertIn("checkout_sha=" + self.head, output)

    @requires_posix_bash
    def test_ai_full_suite_accepts_empty_scope_bound_to_its_snapshot(self):
        result, output = self.verify(
            snapshot=self.snapshot_description(scope=""),
            scope="",
            required=True,
        )
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("test_path=\n", output)
        self.assertIn("snapshot_tree=" + self.tree, output)

    @requires_posix_bash
    def test_stale_github_event_does_not_replace_the_selected_merge(self):
        result, output = self.verify(
            snapshot=self.snapshot_description(),
            base="0" * 40,
            event="0" * 40,
            required=True,
        )
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("snapshot_tree=" + self.tree, output)
        self.assertIn("checkout_sha=" + self.head, output)

    @requires_posix_bash
    def test_source_preparation_recovers_shallow_head_ancestry(self):
        for job in ("test", "spec-lint"):
            job_text = job_block(job)
            checkout = job_text.split("uses: actions/checkout@", 1)[1].split(
                "\n      - ", 1
            )[0]
            # Submodules must come from the verified tree, not the unmerged head.
            self.assertNotIn("submodules:", checkout)
            for use_snapshot in (True, False):
                with (
                    self.subTest(job=job, snapshot=use_snapshot),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    clone = Path(directory) / "checkout"
                    subprocess.run(
                        [
                            "git",
                            "clone",
                            "--depth=1",
                            "--branch=pr",
                            self.repo.as_uri(),
                            str(clone),
                        ],
                        check=True,
                        capture_output=True,
                    )
                    result = subprocess.run(
                        [
                            "bash",
                            "-euo",
                            "pipefail",
                            "-c",
                            step("Prepare selected source and submodules", job_text),
                        ],
                        cwd=clone,
                        env=dict(
                            os.environ,
                            SELECTED_BASE=self.base if use_snapshot else "",
                            SELECTED_TREE=self.tree if use_snapshot else "",
                        ),
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(0, result.returncode, result.stderr)
                    expected = self.tree if use_snapshot else self.head + "^{tree}"
                    expected_tree = subprocess.check_output(
                        ["git", "rev-parse", expected], cwd=self.repo, text=True
                    ).strip()
                    tree = subprocess.check_output(
                        ["git", "rev-parse", "HEAD^{tree}"], cwd=clone, text=True
                    ).strip()
                    self.assertEqual(expected_tree, tree)
                    self.assertTrue((clone / "pr.txt").exists())
                    self.assertEqual(
                        "advanced base\n" if use_snapshot else "base\n",
                        (clone / "base.txt").read_text(),
                    )

    @requires_posix_bash
    def test_source_preparation_verifies_tree_before_initializing_submodules(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            library = directory / "library"
            library.mkdir()

            def git(repo, *args):
                return subprocess.check_output(
                    ["git", "-C", str(repo), *args],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()

            git(library, "init", "--initial-branch=main")
            git(library, "config", "user.name", "CI Snapshot Test")
            git(library, "config", "user.email", "snapshot@example.invalid")
            (library / "version.txt").write_text("old\n")
            git(library, "add", ".")
            git(library, "commit", "-m", "old dependency")
            source = directory / "source"
            git(self.repo, "clone", self.repo.as_uri(), str(source))
            git(source, "config", "user.name", "CI Snapshot Test")
            git(source, "config", "user.email", "snapshot@example.invalid")
            git(source, "checkout", "-B", "pr", self.head)
            git(
                source,
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "add",
                str(library),
                "dependency",
            )
            git(source, "commit", "-am", "add dependency")
            head = git(source, "rev-parse", "HEAD")
            head_tree = git(source, "rev-parse", "HEAD^{tree}")
            (library / "version.txt").write_text("new\n")
            git(library, "commit", "-am", "new dependency")
            revision = git(library, "rev-parse", "HEAD")
            git(source, "checkout", "-b", "selected-base")
            git(source / "dependency", "fetch", "origin")
            git(source / "dependency", "checkout", revision)
            git(source, "commit", "-am", "advance dependency")
            base = git(source, "rev-parse", "HEAD")
            tree = git(source, "rev-parse", "HEAD^{tree}")

            for job in ("test", "spec-lint"):
                for expected_tree in (tree, head_tree):
                    with self.subTest(job=job, matching_tree=expected_tree == tree):
                        clone = directory / f"{job}-{expected_tree}"
                        git(
                            source,
                            "clone",
                            "--depth=1",
                            "--branch=pr",
                            source.as_uri(),
                            str(clone),
                        )
                        self.assertEqual(head, git(clone, "rev-parse", "HEAD"))
                        result = subprocess.run(
                            [
                                "bash",
                                "-euo",
                                "pipefail",
                                "-c",
                                step(
                                    "Prepare selected source and submodules",
                                    job_block(job),
                                ),
                            ],
                            cwd=clone,
                            env=dict(
                                os.environ,
                                SELECTED_BASE=base,
                                SELECTED_TREE=expected_tree,
                                # Only this local fixture uses file:// submodules.
                                GIT_ALLOW_PROTOCOL="file",
                            ),
                            capture_output=True,
                            text=True,
                        )
                        if expected_tree == tree:
                            self.assertEqual(0, result.returncode, result.stderr)
                            self.assertEqual(
                                revision, git(clone / "dependency", "rev-parse", "HEAD")
                            )
                            self.assertEqual(
                                "new\n", (clone / "dependency/version.txt").read_text()
                            )
                        else:
                            self.assertNotEqual(0, result.returncode)
                            self.assertFalse((clone / "dependency/.git").exists())

    @requires_posix_bash
    def test_stale_or_malformed_automatic_snapshots_fail_before_scheduling(self):
        correct = self.snapshot_description()
        digest = hashlib.sha256(b"tests/gdn").hexdigest()[:16]
        for settings in (
            {"snapshot": "malformed"},
            {"snapshot": " ".join((self.base, self.merge, "0" * 40, digest))},
            {"snapshot": correct, "head": "0" * 40},
            {"snapshot": correct, "scope": ""},
            {"snapshot": correct, "scope": "tests/a-different-command"},
        ):
            with self.subTest(settings=settings):
                result, output = self.verify(**settings)
                self.assertNotEqual(0, result.returncode)
                self.assertNotIn("test_path=", output)

    def snapshot_description(self, scope="tests/gdn"):
        digest = hashlib.sha256(scope.encode()).hexdigest()[:16]
        return " ".join((self.base, self.merge, self.tree, digest))

    @requires_posix_bash
    def test_focused_label_never_falls_back_if_another_command_clears_metadata(self):
        for snapshot in (None, ""):
            with self.subTest(snapshot=snapshot):
                result, output = self.verify(snapshot=snapshot, scope="", required=True)
                self.assertNotEqual(0, result.returncode)
                self.assertNotIn("test_path=", output)

    @requires_posix_bash
    def test_only_focused_and_existing_run_labels_authorize_pr_ci(self):
        for label, authorized in (
            ("run-ci-focused", True),
            ("run-ci", True),
            ("unrelated", False),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "output"
                body = step("Check authorization", PR_WORKFLOW_TEXT).replace(
                    "${{ github.event_name }}", "pull_request"
                )
                result = subprocess.run(
                    ["bash", "-euo", "pipefail", "-c", body],
                    env=dict(
                        os.environ,
                        GITHUB_OUTPUT=str(output),
                        EVENT_NAME="pull_request",
                        EVENT_REF="refs/pull/42/merge",
                        EVENT_ACTION="labeled",
                        LABEL_NAME=label,
                    ),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual(
                    f"authorized={str(authorized).lower()}\n", output.read_text()
                )
        self.assertIn(
            "REQUIRE_SNAPSHOT: ${{ github.event.label.name == 'run-ci-focused' }}",
            PR_WORKFLOW_TEXT,
        )

    @requires_posix_bash
    def test_manual_full_and_legacy_requests_do_not_require_snapshot_metadata(self):
        for snapshot in (None, ""):
            for requested_scope in ("", "tests/gdn"):
                with self.subTest(snapshot=snapshot, scope=requested_scope):
                    result, output = self.verify(
                        snapshot=snapshot, scope=requested_scope
                    )
                    self.assertEqual(0, result.returncode, result.stderr)
                    self.assertIn("test_path=" + requested_scope + "\n", output)

    def test_setup_checkout_uses_the_event_commit(self):
        self.assertIn("ref: ${{ github.sha }}", job_block("setup", PR_WORKFLOW_TEXT))


if __name__ == "__main__":
    unittest.main()
