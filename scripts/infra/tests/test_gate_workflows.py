"""CPU regressions for trusted workflow routing and status recovery."""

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
from pathlib import Path
from unittest import mock
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = ROOT / "scripts/infra"
sys.path.insert(0, str(SCRIPTS_DIR / "pr_checks"))
import check_bot_run_request as gate
import test_check_bot_run_request as bot_tests


def inline_script(path):
    return textwrap.dedent(
        re.search(
            r"python3 - <<'PYTHON'\n(.*?)\n[ \t]+PYTHON", path.read_text(), re.S
        ).group(1)
    )


class WorkflowRecoveryTests(unittest.TestCase):
    def test_workflow_contract_and_inline_fallback_pagination(self):
        trigger = (ROOT / ".github/workflows/bot-run-request-trigger.yml").read_text()
        source = (ROOT / ".github/workflows/bot-run-request-check.yml").read_text()
        self.assertIn("permissions: {}", trigger)
        self.assertNotIn("branches: [main]", trigger)
        self.assertIn("github.event.pull_request.stack.base.ref == 'main'", trigger)
        self.assertIn(
            "github.event.pull_request.head.repo.full_name == github.repository",
            trigger,
        )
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
            self.assertEqual(
                ("POST", f"/repos/org/repo/statuses/{h}"),
                (req.get_method(), parsed.path),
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
        add_status("success")
        statuses[-1]["target_url"] = "https://github.com/org/repo/actions/runs/7"
        run(HEAD_SHA="", EVENT_NAME="issue_comment", COMMENT_ACTION="created")
        self.assertEqual("error", latest())
        pr_state["head"]["sha"] = "c" * 40
        before = len(statuses)
        run(HEAD_SHA=h, EVENT_NAME="workflow_run")
        self.assertEqual(before, len(statuses))
        pr_state["head"]["sha"] = h

        add_status("pending")
        run(HEAD_SHA="", EVENT_NAME="issue_comment", COMMENT_ACTION="created")
        self.assertEqual("error", latest())
        add_status("success")
        run(HEAD_SHA=h, EVENT_NAME="workflow_run", COMMENT_ACTION="")
        self.assertEqual("error", latest())

        # The pre-checkout pending/error path must also pin upper PRs to their own head.
        repo = {"full_name": "org/repo"}
        pr_state["base"] = {"ref": "lower", "repo": repo}
        pr_state["head"]["repo"] = repo
        pr_state["stack"] = {"base": {"ref": "main"}}
        for state in ("pending", "error"):
            run(HEAD_SHA=h, EVENT_NAME="workflow_run", BOT_GATE_STATE=state)
            self.assertEqual(state, latest())
        before = len(statuses)
        pr_state["head"]["repo"] = {"full_name": "fork/repo"}
        run(HEAD_SHA=h, EVENT_NAME="workflow_run")
        pr_state["head"]["repo"] = repo
        pr_state["stack"] = None
        run(HEAD_SHA=h, EVENT_NAME="workflow_run")
        self.assertEqual(before, len(statuses))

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
            "github.ref == format('refs/heads/{0}', github.event.repository.default_branch)",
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

    def test_comment_and_known_event_numbers_reach_the_evaluator(self):
        if not shutil.which("node"):
            self.skipTest("Node is required to execute the github-script resolver")
        runner = """
const fs = require('fs');
const c = JSON.parse(fs.readFileSync(0, 'utf8'));
Object.assign(process.env, c.env);
let reads = 0;
const statuses = [];
const github = {rest: {pulls: {
  get: async () => { reads++; throw Error('503'); }, list: () => {}
}, repos: {
  listPullRequestsAssociatedWithCommit: async () => ({data: c.associated || c.peers}),
  createCommitStatus: async (args) => { statuses.push(args); return {data: {}}; },
}}, paginate: async (_, args) => c.peers.filter(p => !args.base || p.base.ref === args.base)};
const AsyncFunction = Object.getPrototypeOf(async function(){}).constructor;
new AsyncFunction('github', 'context', 'core', c.script)(github,
  {repo: {owner: 'org', repo: 'repo'}, serverUrl: 'https://github.com', runId: 7},
  {info: () => {}, warning: () => {}})
  .then(result => process.stdout.write(JSON.stringify({result, reads, statuses})))
  .catch(e => { console.error(e); process.exitCode = 1; });
"""
        peer = {
            "number": 43,
            "state": "open",
            "head": {"sha": "a" * 40},
            "base": {"ref": "main", "repo": {"full_name": "org/repo"}},
        }
        for name in ("bot-run-request-check.yml", "pr-api-compatibility-report.yml"):
            source = (ROOT / ".github/workflows" / name).read_text()
            body = source.split("          script: |\n", 1)[1]
            lines = []
            for line in body.splitlines():
                if line and not line.startswith("            "):
                    break
                lines.append(line[12:])
            script = "\n".join(lines)
            cases = [({"EVENT_NAME": "workflow_run", "CANDIDATE_PR": "42"}, "42")]
            if name.startswith("bot-"):
                bot_script = script
                cases += [
                    ({"EVENT_NAME": "issue_comment", "ISSUE_PR_NUMBER": "42"}, "42"),
                    ({"EVENT_NAME": "issue_comment", "ISSUE_PR_NUMBER": "bad"}, ""),
                ]
            else:
                cases += [
                    ({"EVENT_NAME": "workflow_run", "CANDIDATE_PR": ""}, "43"),
                    (
                        {
                            "EVENT_NAME": "workflow_run",
                            "CANDIDATE_PR": "",
                            "PEER_COUNT": "2",
                        },
                        "",
                    ),
                ]
            for env, expected in cases:
                with self.subTest(workflow=name, env=env):
                    data = {
                        "script": script,
                        "env": {"HEAD_SHA": "a" * 40, **env},
                        "peers": [
                            {**peer, "number": 43 + i}
                            for i in range(int(env.get("PEER_COUNT", "1")))
                        ],
                    }
                    result = subprocess.run(
                        ["node", "-e", runner],
                        input=json.dumps(data),
                        text=True,
                        capture_output=True,
                        check=True,
                    )
                    payload = json.loads(result.stdout)
                    self.assertEqual(
                        {"result": expected, "reads": 0},
                        {"result": payload["result"], "reads": payload["reads"]},
                    )
                    if env.get("PEER_COUNT") == "2":
                        self.assertEqual(1, len(payload["statuses"]))
                        self.assertEqual(
                            ("a" * 40, "failure", "API compatibility"),
                            (
                                payload["statuses"][0]["sha"],
                                payload["statuses"][0]["state"],
                                payload["statuses"][0]["context"],
                            ),
                        )
                        self.assertIn("shared", payload["statuses"][0]["description"])
                    else:
                        self.assertEqual([], payload["statuses"])
        # Exercise the associated-commit lookup and the paginated fallback.
        for head_repo, trunk, expected in (
            ("org/repo", "main", "43"),
            ("fork/repo", "main", ""),
            ("org/repo", "release", ""),
        ):
            upper = {
                **peer,
                "head": {**peer["head"], "repo": {"full_name": head_repo}},
                "base": {**peer["base"], "ref": "lower"},
                "stack": {"base": {"ref": trunk}},
            }
            for associated in ([upper], []):
                data = {
                    "script": bot_script,
                    "env": {
                        "EVENT_NAME": "workflow_run",
                        "HEAD_SHA": "a" * 40,
                        "CANDIDATE_PR": "",
                    },
                    "associated": associated,
                    "peers": [upper],
                }
                payload = json.loads(
                    subprocess.check_output(
                        ["node", "-e", runner], input=json.dumps(data), text=True
                    )
                )
                self.assertEqual(expected, payload["result"])
        # The deferred lookup still rejects a closed PR or an unrelated branch.
        for key, value in (("state", "closed"), ("base", {"ref": "release"})):
            fixture = bot_tests.TransportTests()
            fixture.setUp()
            fixture.pr[key] = value
            self.assertIsNone(gate.run_pr(fixture.client, 42))
            fixture.publisher.request.assert_not_called()
        bot_workflow = (
            ROOT / ".github/workflows/bot-run-request-check.yml"
        ).read_text()
        self.assertIn("queue: max", bot_workflow)
        self.assertNotIn("cancel-in-progress: true", bot_workflow)

    def _assert_head_capture(self, workflow: Path, step_name: str) -> str:
        source = workflow.read_text()
        section = source.split(f"      - name: {step_name}\n", 1)[1].split(
            "      - name:", 1
        )[0]
        script = textwrap.dedent(section.split("        run: |\n", 1)[1])
        h1, h2 = "a" * 40, "c" * 40
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_gh = root / "gh"
            fake_gh.write_text(
                '#!/bin/sh\necho call >> "$CALLS_FILE"\n'
                'n=$(wc -l < "$CALLS_FILE")\n'
                'if [ "$n" -le "${FAIL_FIRST:-0}" ]; then exit 1; fi\n'
                'echo "$REMOTE_HEAD"\n'
            )
            fake_gh.chmod(0o755)
            fake_sleep = root / "sleep"
            fake_sleep.write_text("#!/bin/sh\nexit 0\n")
            fake_sleep.chmod(0o755)
            for event_head, remote_head, fail_first, calls, success in (
                (h1, h2, 0, 0, True),
                ("", h1, 0, 1, True),
                ("", h1, 1, 2, True),
                ("", h1, 3, 3, False),
                ("", "bad", 0, 3, False),
            ):
                output, counter = root / "output", root / "calls"
                output.write_text("")
                counter.write_text("")
                env = {
                    **os.environ,
                    "PATH": str(root) + os.pathsep + os.environ["PATH"],
                    "EVENT_HEAD_SHA": event_head,
                    "REMOTE_HEAD": remote_head,
                    "FAIL_FIRST": str(fail_first),
                    "GITHUB_OUTPUT": str(output),
                    "CALLS_FILE": str(counter),
                    "GITHUB_REPOSITORY": "org/repo",
                    "PR_NUMBER": "42",
                }
                result = subprocess.run(
                    ["bash", "-e", "-c", script],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(success, result.returncode == 0)
                self.assertEqual(calls, len(counter.read_text().splitlines()))
                self.assertEqual(f"sha={h1}\n" if success else "", output.read_text())
        self.assertEqual(3, source.count("HEAD_SHA: ${{ steps.head.outputs.sha }}"))
        self.assertIn("steps.head.outputs.sha != ''", source)
        return source

    def test_manual_api_head_capture_and_publication_use_one_sha(self):
        workflow = ROOT / ".github/workflows/pr-api-compatibility-report.yml"
        self._assert_head_capture(workflow, "Capture scan head")
        h1, h2 = "a" * 40, "c" * 40
        heads, posts = iter([h1, h2]), []

        def fake_open(req, timeout=60):
            if req.get_method() == "GET":
                return io.BytesIO(
                    json.dumps(
                        {
                            "state": "open",
                            "base": {"ref": "main"},
                            "head": {"sha": next(heads)},
                        }
                    ).encode()
                )
            posts.append(req.full_url)
            return io.BytesIO(b"{}")

        env = {
            "GH_TOKEN": "dummy",
            "GITHUB_API_URL": "https://api.example",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_REPOSITORY": "org/repo",
            "GITHUB_RUN_ID": "1",
            "PR_NUMBER": "42",
            "HEAD_SHA": h1,
            "API_GATE_STATE": "pending",
            "API_GATE_DESCRIPTION": "pending",
        }
        with (
            patch.dict(os.environ, env),
            patch("urllib.request.urlopen", side_effect=fake_open),
        ):
            exec(compile(inline_script(workflow), "<api-pending>", "exec"), {})
        self.assertEqual([f"https://api.example/repos/org/repo/statuses/{h1}"], posts)

    def test_post_write_failure_cannot_preserve_this_runs_success(self):
        fixture = bot_tests.TransportTests()
        fixture.setUp()
        fixture.client.comments.return_value = [
            bot_tests.comment(bot_tests.ACK, True, 11)
        ]
        fixture.client.shared_head.side_effect = [
            False,
            gate.TargetSelectionError("502"),
        ]
        fixture.publisher.request.side_effect = [
            None,
            gate.TargetSelectionError("status write failed"),
        ]
        with self.assertRaisesRegex(gate.TargetSelectionError, "status write failed"):
            gate.run_pr(
                fixture.client, 42, event_name="issue_comment", comment_action="created"
            )
        success_write, error_write = fixture.publisher.request.call_args_list
        status = success_write.args[2]
        self.assertEqual("success", status["state"])
        self.assertEqual("error", error_write.args[2]["state"])
        posts = []

        def fake_open(req, timeout=60):
            if req.get_method() == "GET" and "/pulls/" in req.full_url:
                return io.BytesIO(json.dumps(fixture.pr).encode())
            if req.get_method() == "GET":
                return io.BytesIO(
                    json.dumps(
                        [
                            {
                                **status,
                                "id": 10,
                                "creator": {"login": "github-actions[bot]"},
                            }
                        ]
                    ).encode()
                )
            self.assertEqual(
                "https://api.example/repos/upstream/flashinfer/statuses/" + "a" * 40,
                req.full_url,
            )
            posts.append(json.loads(req.data))
            return io.BytesIO(b"{}")

        env = {
            "GH_TOKEN": "dummy",
            "GITHUB_API_URL": "https://api.example",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_REPOSITORY": "upstream/flashinfer",
            "GITHUB_RUN_ID": "99",
            "PR_NUMBER": "42",
            "HEAD_SHA": "",
            "EVENT_NAME": "issue_comment",
            "COMMENT_ACTION": "created",
            "BOT_GATE_STATE": "error",
            "BOT_GATE_DESCRIPTION": "failed",
        }
        with (
            patch.dict(os.environ, env),
            patch("urllib.request.urlopen", side_effect=fake_open),
        ):
            exec(
                compile(
                    inline_script(ROOT / ".github/workflows/bot-run-request-check.yml"),
                    "<bot-fallback>",
                    "exec",
                ),
                {},
            )
        self.assertEqual(["error"], [post["state"] for post in posts])

    def test_bot_head_capture_pins_comment_and_manual_fallback_to_start_sha(self):
        workflow = ROOT / ".github/workflows/bot-run-request-check.yml"
        self._assert_head_capture(workflow, "Capture evaluation head")
        h1, h2 = "a" * 40, "c" * 40

        # After a push from h1 -> h2, a failed comment/manual job pinned to h1 must not write error to h2.
        posts = []

        def fake_open(req, timeout=60):
            if req.get_method() == "GET" and "/pulls/" in req.full_url:
                return io.BytesIO(
                    json.dumps(
                        {
                            "state": "open",
                            "base": {"ref": "main"},
                            "head": {"sha": h2},
                        }
                    ).encode()
                )
            posts.append(req.full_url)
            return io.BytesIO(b"{}")

        for event_name, action in (
            ("issue_comment", "deleted"),
            ("workflow_dispatch", ""),
        ):
            env = {
                "GH_TOKEN": "dummy",
                "GITHUB_API_URL": "https://api.example",
                "GITHUB_SERVER_URL": "https://github.com",
                "GITHUB_REPOSITORY": "org/repo",
                "GITHUB_RUN_ID": "99",
                "PR_NUMBER": "42",
                "HEAD_SHA": h1,
                "EVENT_NAME": event_name,
                "COMMENT_ACTION": action,
                "BOT_GATE_STATE": "error",
                "BOT_GATE_DESCRIPTION": "failed",
            }
            with (
                patch.dict(os.environ, env),
                patch("urllib.request.urlopen", side_effect=fake_open),
            ):
                exec(compile(inline_script(workflow), "<bot-pinned>", "exec"), {})
        self.assertEqual([], posts)
