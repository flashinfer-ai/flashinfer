#!/usr/bin/env python3
"""Publish a response-only internal /bot run gate without posting PR comments."""

import argparse
import base64
import copy
from dataclasses import dataclass
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import time

from ai_test_scope import (
    GitHub,
    TargetSelectionError,
    _public_prose,
    _remaining,
)
from bot_run_rules import (
    EXEMPT_CLASSIFICATIONS,
    classify_bot_run,
    classify_deterministic,
)

# The required merge gate is a single commit status on the PR head whose
# Details link opens this workflow run's Actions Summary. No separate check run
# is created.
STATUS_CONTEXT = "Bot Run Request Check"
BOT_ID = 236526959  # Stable GitHub account ID; never rely on copied display text.
PUBLIC_NOTE = "<!-- flashinfer-bot:ci-bot-commands-note -->"
# Python source is compared locally and does not consume model context.
MAX_PYTHON_DOC_SOURCE_BYTES = 1_000_000
MAX_STACK_DEPTH = 100
OPEN_HEADS_QUERY = """
query($owner: String!, $repo: String!, $cursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequests(first: 100, after: $cursor, states: OPEN) {
      nodes { number headRefOid }
      pageInfo { hasNextPage endCursor }
    }
  }
}
"""


def eligible_pr(client, pr, expected_head=None):
    """Keep direct main PRs and verify upper layers against GitHub's own stack."""
    if pr["state"] != "open" or (expected_head and pr["head"]["sha"] != expected_head):
        return False
    if pr["base"]["ref"] == "main":
        return True
    stack = pr.get("stack")
    if not stack:
        return False

    # A branch with an open PR is not proof of stack membership. Read the
    # ordered stack once, without resolving arbitrary branch names or forks.
    try:
        if stack["base"]["ref"] != "main":
            return False
        repo = pr["base"]["repo"]
        head_repo = pr["head"]["repo"]
        if (
            repo["full_name"] != client.repository
            or head_repo["full_name"] != client.repository
        ):
            return False
        number = stack["number"]
        if (
            type(number) is not int
            or number <= 0
            or type(repo["id"]) is not int
            or head_repo["id"] != repo["id"]
        ):
            raise ValueError("invalid stack or repository identity")
        snapshot = client.request(f"repos/{client.repository}/stacks/{number}")
        members = snapshot["pull_requests"]
        if (
            snapshot.get("errors")
            or snapshot["number"] != number
            or snapshot["open"] is not True
            or snapshot["base"]["ref"] != "main"
            or not isinstance(members, list)
            or not 2 <= len(members) <= MAX_STACK_DEPTH
        ):
            raise ValueError("invalid stack")
        parent = "main"
        refs = {parent}
        numbers = set()
        for member in members:
            # GitHub keeps merged layers in the list after retargeting the
            # first remaining PR to main. Never skip gaps in the open chain.
            if not numbers and member["state"] == "closed" and member.get("merged_at"):
                continue
            head, base = member["head"], member["base"]
            if (
                member["state"] != "open"
                or head["repo"]["id"] != repo["id"]
                or base["repo"]["id"] != repo["id"]
                or base["ref"] != parent
                or not isinstance(head["ref"], str)
                or not head["ref"]
                or head["ref"] in refs
                or type(member["number"]) is not int
                or member["number"] in numbers
            ):
                raise ValueError("invalid stack member")
            if member["number"] == pr["number"]:
                if (
                    base["ref"] == pr["base"]["ref"]
                    and head["ref"] == pr["head"]["ref"]
                    and head["sha"] == pr["head"]["sha"]
                ):
                    return True
                break
            parent = head["ref"]
            refs.add(parent)
            numbers.add(member["number"])
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        # An unverifiable peer must not be silently ignored by shared_head.
        raise TargetSelectionError("GitHub stack evidence is incomplete") from error
    raise TargetSelectionError("Current PR missing or changed in GitHub stack")


def is_run_command(body):
    """Match a command at the start, as the internal bot does; ignore examples."""
    return bool(re.match(r"\A[ \t]*/bot[ \t]+run(?:[ \t\r\n]|$)", body.strip(), re.I))


def is_bot_response(item):
    user = item.get("user", {})
    if user.get("id") != BOT_ID or user.get("login", "").lower() != "flashinfer-bot":
        return False
    body = item.get("body", "").strip()
    if (
        not body
        or body.startswith((">", "`", "~"))
        or PUBLIC_NOTE in body
        or re.search(r"@+flashinfer-bot\b", body, re.I)
    ):
        return False
    # Internal acknowledgements may follow scope/cost or stacked-PR notes.
    if not body.startswith("##") and "\n\n---\n\n" in body:
        body = body.rsplit("\n\n---\n\n", 1)[1].strip()
    if body.startswith("**Stacked PR**") and "\n\n" in body:
        body = body.split("\n\n", 1)[1].strip()
    # These are the internal service's replies, including failures/advice. Public
    # Actions suggestions carry a different marker and must not satisfy this gate.
    patterns = (
        r"(?:[A-Za-z]+\s+)?MR \[!\d+\].*?(?:pipeline|trigger failed)",
        r"\*\*AI[- ](?:found|suggested|recommends|could not).*?No CI pipeline was started",
        r"\*\*Automatic target selection unavailable\.\*\*",
        r"The PR changed during target selection\. No CI pipeline was started",
        r"Invalid `/bot run` path\(s\):",
        r"Too many test paths \(",
        r"@\S+ is not authorized to trigger this CI job\.",
        r"\*\*Mirroring Failed\*\*",
        r"\*\*Warning\*\*: Failed to sync latest changes\.",
        r"\*\*Error\*\*: Failed to update branch\.",
        r"The PR head or base changed before CI launch\. No pipeline was started",
        r"\[(?:SUCCESS|FAILED|FAILURE|CANCELED)\] Pipeline \[#\d+\]",
    )
    return any(re.match(pattern, body, re.S | re.I) for pattern in patterns)


@dataclass(frozen=True)
class Result:
    conclusion: str
    reason: str
    title: str
    summary: str
    analysis: dict = None


def evidence_link(item, label):
    # Construct the link from validated IDs, not a comment-supplied URL/body.
    url = item.get("html_url", "")
    if re.fullmatch(
        r"https://github\.com/[\w.-]+/[\w.-]+/pull/\d+#issuecomment-\d+", url
    ):
        return f"[{label}]({url})"
    return f"{label} (comment #{int(item['id'])})"


def bot_response_result(comments):
    reply = next((item for item in reversed(comments) if is_bot_response(item)), None)
    if reply:
        return Result(
            "success",
            "bot_response_found",
            "Bot response found",
            evidence_link(reply, "Internal bot response")
            + "\n\nSource analysis skipped. Pipeline creation, result and commit correspondence are not evaluated.",
        )
    return None


def evaluate(comments, analyze):
    return bot_response_result(comments) or evaluate_impact(comments, analyze)


def evaluate_impact(comments, analyze):
    command = next(
        (item for item in reversed(comments) if is_run_command(item.get("body", ""))),
        None,
    )
    try:
        impact = analyze()
    except (TargetSelectionError, ValueError) as error:
        impact = {
            "classification": "unknown",
            "reason": str(error),
            "evidence_paths": [],
        }
    kind = impact["classification"]
    details = _public_prose(
        impact["reason"],
        (os.getenv("GH_TOKEN"), os.getenv("GITHUB_TOKEN")),
        limit=1500,
    )
    if impact.get("evidence_paths"):
        details += "\n\nEvidence: " + ", ".join(
            html.escape(path) for path in impact["evidence_paths"]
        )
    if kind in EXEMPT_CLASSIFICATIONS:
        if kind == "experimental_only":
            details += (
                "\n\nExperimental-only changes. `/bot run` is optional. "
                "To run a specific experimental test via the bot, use "
                "`/bot run tests/experimental/<test-file>.py`. "
                "`/bot run all` skips this directory."
            )
        return Result("success", kind, "Bot run not required", details, impact)
    if kind == "unknown":
        title, reason = "Unable to establish a bot-run exemption", "unknown"
        details += "\n\nNo exemption could be established. Comment `/bot run` and wait for the internal bot response."
    elif command:
        title, reason = "Waiting for flashinfer-bot", "waiting_for_bot"
    else:
        title, reason = "Bot run required", "command_missing"
        details += "\n\nComment `/bot run` and wait for `flashinfer-bot` to reply."
    if command:
        details += (
            "\n\nDetected "
            + evidence_link(command, "/bot run command")
            + "; waiting for the bot response."
        )
    return Result("failure", reason, title, details, impact)


class PublicationBaseError(TargetSelectionError):
    """Base verification stopped publication before the commit-status write."""

    def __init__(self, message, *, changed=False):
        super().__init__(message)
        self.changed = changed


class Client(GitHub):
    def run_url(self):
        run = os.getenv("GITHUB_RUN_ID")
        if not run:
            return None
        return f"https://github.com/{self.repository}/actions/runs/{int(run)}"

    def get_pr_files_at(self, pr, base_sha):
        head_sha = pr["head"]["sha"]
        if not all(
            isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}", sha)
            for sha in (base_sha, head_sha)
        ):
            raise TargetSelectionError("Invalid pinned comparison commits")
        comparison = self.request(
            f"repos/{self.repository}/compare/{base_sha}...{head_sha}?per_page=1"
        )
        files = comparison.get("files") if isinstance(comparison, dict) else None
        if (
            not isinstance(files, list)
            or len(files) != pr.get("changed_files")
            or any(
                not isinstance(item, dict) or not isinstance(item.get("filename"), str)
                for item in files
            )
            or not isinstance(comparison.get("base_commit"), dict)
            or comparison.get("base_commit", {}).get("sha") != base_sha
        ):
            # GitHub's immutable compare response contains at most 300 files.
            # Never use a partial list to grant a documentation/CPU exemption.
            raise TargetSelectionError("Pinned changed-file comparison is incomplete")
        merge_base = comparison.get("merge_base_commit")
        self._comparison = (
            base_sha,
            head_sha,
            merge_base.get("sha") if isinstance(merge_base, dict) else None,
        )
        return files

    def python_sources_at(self, pr, base_sha, paths):
        head_sha = pr["head"]["sha"]
        comparison = getattr(self, "_comparison", None)
        if not comparison or comparison[:2] != (base_sha, head_sha):
            return
        merge_base = comparison[2]
        if not isinstance(merge_base, str) or not re.fullmatch(
            r"[0-9a-f]{40}", merge_base
        ):
            return

        deadline = self.deadline
        self.deadline = min(deadline, time.monotonic() + 25)
        try:
            entries = []
            for sha in (merge_base, head_sha):
                response = self.request(
                    f"repos/{self.repository}/git/trees/{sha}?recursive=1"
                )
                if not isinstance(response, dict) or response.get("truncated"):
                    return
                entries.append(
                    {
                        entry["path"]: entry
                        for entry in response["tree"]
                        if entry["path"] in paths and entry["type"] == "blob"
                    }
                )
            for path in sorted(paths):
                before, after = (tree.get(path, {}) for tree in entries)
                if before.get("mode") not in ("100644", "100755") or (
                    before["mode"] != after.get("mode")
                ):
                    return
                texts = []
                for entry in (before, after):
                    if (
                        entry.get("size", MAX_PYTHON_DOC_SOURCE_BYTES + 1)
                        > MAX_PYTHON_DOC_SOURCE_BYTES
                    ):
                        return
                    blob = self.request(
                        f"repos/{self.repository}/git/blobs/{entry['sha']}"
                    )
                    if not isinstance(blob, dict) or blob.get("encoding") != "base64":
                        return
                    text = base64.b64decode(blob["content"])
                    git_blob = f"blob {len(text)}\0".encode() + text
                    if (
                        len(text) > MAX_PYTHON_DOC_SOURCE_BYTES
                        or hashlib.sha1(git_blob).hexdigest() != entry["sha"]
                    ):
                        return
                    texts.append(text)
                yield path, texts
        except (KeyError, TypeError, ValueError):
            # Non-transport malformed payload; do not grant an exemption.
            return
        finally:
            self.deadline = deadline

    def request(self, endpoint, method="GET", data=None, *, retry_safe=False):
        args = ["gh", "api", "--method", method, endpoint]
        if data is not None:
            args += ["--input", "-"]
        max_attempts = 3 if retry_safe or method.upper() in ("GET", "HEAD") else 1
        last_error = None
        for attempt in range(max_attempts):
            try:
                response = subprocess.run(
                    args,
                    input=json.dumps(data) if data is not None else None,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=_remaining(self.deadline, 45),
                )
                if len(response.stdout) > 10_000_000:
                    raise TargetSelectionError(
                        "GitHub response exceeds the evidence size limit"
                    )
                return json.loads(response.stdout) if response.stdout.strip() else None
            except (subprocess.SubprocessError, OSError, ValueError) as error:
                last_error = error
                if attempt + 1 < max_attempts:
                    try:
                        time.sleep(min(2**attempt, _remaining(self.deadline, 4)))
                        continue
                    except TargetSelectionError:
                        break
        raise TargetSelectionError(
            f"GitHub {method} request failed; check permissions or rerun the check"
        ) from last_error

    def has_bot_response_success(self, pr):
        statuses = self.pages(
            f"repos/{self.repository}/commits/{pr['head']['sha']}/statuses"
        )
        matching = [
            item
            for item in statuses
            if item.get("context") == STATUS_CONTEXT
            and (item.get("creator") or {}).get("login") == "github-actions[bot]"
        ]
        if not matching:
            return False
        latest = max(matching, key=lambda item: item.get("id", 0))
        return (
            latest.get("state") == "success"
            and latest.get("description") == "Bot response found"
        )

    def pages(self, endpoint, field=None):
        items = []
        for page in range(1, 101):
            data = self.request(
                f"{endpoint}{'&' if '?' in endpoint else '?'}per_page=100&page={page}"
            )
            batch = data[field] if field else data
            items.extend(batch)
            if len(batch) < 100:
                return items
        raise TargetSelectionError(
            "GitHub comment history exceeds 100 pages; evidence is incomplete"
        )

    def comments(self, number):
        return self.pages(f"repos/{self.repository}/issues/{number}/comments")

    def shared_head(self, pr):
        owner, repo = self.repository.split("/", 1)
        cursor = None
        seen = set()
        found_current_head = False
        for _ in range(100):
            response = self.request(
                "graphql",
                method="POST",
                data={
                    "query": OPEN_HEADS_QUERY,
                    "variables": {"owner": owner, "repo": repo, "cursor": cursor},
                },
                retry_safe=True,
            )
            try:
                if response.get("errors"):
                    raise ValueError("partial GraphQL response")
                page = response["data"]["repository"]["pullRequests"]
                nodes = page["nodes"]
                if not isinstance(nodes, list):
                    raise ValueError("missing PR heads")
                for other in nodes:
                    number, sha = other["number"], other["headRefOid"]
                    if type(number) is not int or not isinstance(sha, str) or not sha:
                        raise ValueError("missing PR head")
                    if sha != pr["head"]["sha"]:
                        continue
                    # Keep the sweep narrow. Only matching heads need PR details.
                    candidate = self.get_pr_details(number)
                    if candidate["number"] != number or candidate["head"]["sha"] != sha:
                        raise ValueError("PR head changed during lookup")
                    if not eligible_pr(self, candidate):
                        continue
                    if number != pr["number"]:
                        return True
                    if candidate["base"]["ref"] != pr["base"]["ref"]:
                        raise ValueError("current PR base changed during lookup")
                    found_current_head = True
                info = page["pageInfo"]
                if info["hasNextPage"] is False:
                    if not found_current_head:
                        raise ValueError("current PR head missing from open PRs")
                    return False
                cursor = info["endCursor"]
                if info["hasNextPage"] is not True or not isinstance(cursor, str):
                    raise ValueError("missing next page")
                if not cursor or cursor in seen:
                    raise ValueError("repeated page")
                seen.add(cursor)
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise TargetSelectionError(
                    "GitHub open-PR head lookup returned incomplete evidence"
                ) from error
        raise TargetSelectionError("GitHub open-PR head lookup exceeds 100 pages")

    def set_status(
        self,
        pr,
        state,
        description,
        target_url=None,
        *,
        base_sha=None,
        verify_base=False,
    ):
        data = {"state": state, "context": STATUS_CONTEXT}
        data["description"] = description[:140]
        if target_url:
            data["target_url"] = target_url
        if verify_base and base_sha is not None:
            # The Statuses API cannot condition a head status write on the base
            # ref. Recheck immediately before posting to minimize the window
            # between the ref read and the status write.
            try:
                current_base = self.get_current_base_sha(pr)
            except TargetSelectionError as error:
                raise PublicationBaseError(str(error)) from error
            if current_base != base_sha:
                raise PublicationBaseError(
                    "Base changed before publication", changed=True
                )
        return self.request(
            f"repos/{self.repository}/statuses/{pr['head']['sha']}", "POST", data
        )


def docs_only(changed, expected_count, read_python_sources=None):
    decision = classify_deterministic(changed, expected_count, read_python_sources)
    return bool(decision and decision["classification"] == "docs_only")


def shared_head_result():
    return Result(
        "failure",
        "shared_head",
        "Head commit is shared by multiple open PRs",
        "Multiple open PRs targeting main share this head commit; push a distinct commit before retrying.",
    )


def stale_result(will_retry):
    return Result(
        "failure",
        "stale_evaluation",
        "PR changed during evaluation",
        "The captured head/base changed. "
        + (
            "Re-evaluating the current snapshot once."
            if will_retry
            else "Rerun this check against the current snapshot."
        ),
    )


def evidence_error(error):
    return Result(
        "error",
        "evidence_error",
        "Unable to read bot request evidence",
        _public_prose(str(error)),
    )


def run_pr(
    client,
    number,
    *,
    expected_head=None,
    event_name="",
    comment_action="",
):
    for attempt in range(2):
        pr = copy.deepcopy(client.get_pr_details(number))
        if not eligible_pr(client, pr, expected_head):
            return None
        run_url = client.run_url()
        base_sha = None
        retry = False
        result = None
        try:
            comments = client.comments(number)
            result = bot_response_result(comments)
        except TargetSelectionError as error:
            result = evidence_error(error)

        if result is None:
            client.set_status(pr, "pending", "Checking bot run request", run_url)
            try:
                base_sha = client.get_current_base_sha(pr)
                changed = client.get_pr_files_at(pr, base_sha)
                decision = classify_bot_run(
                    changed,
                    pr.get("changed_files"),
                    lambda paths: client.python_sources_at(pr, base_sha, paths),
                )
                result = evaluate_impact(comments, lambda: decision)
            except TargetSelectionError as error:
                result = evidence_error(error)

        if result.reason != "evidence_error":
            try:
                latest = client.get_pr_details(number)
                eligible = eligible_pr(client, latest, expected_head)
                fresh = (
                    eligible
                    and latest["head"]["sha"] == pr["head"]["sha"]
                    and latest["base"]["ref"] == pr["base"]["ref"]
                )
                if not fresh:
                    retry = eligible
                    result = stale_result(attempt == 0 and retry)
                elif result.conclusion == "success" and client.shared_head(pr):
                    result = shared_head_result()
            except TargetSelectionError as error:
                result = evidence_error(error)

        preserved = False
        if result.reason == "evidence_error" and not (
            event_name == "issue_comment" and comment_action in ("edited", "deleted")
        ):
            deadline = client.deadline
            client.deadline = time.monotonic() + 30
            try:
                if client.has_bot_response_success(pr) and not client.shared_head(pr):
                    preserved = True
                    result = Result(
                        "success",
                        "preserved_bot_response",
                        "Bot response found",
                        "Preserved existing verified Bot response success after transient evidence read error: "
                        + result.summary,
                    )
            except TargetSelectionError:
                pass
            finally:
                client.deadline = deadline

        # A read can exhaust the evidence deadline. Give commit-status
        # publication its own bounded budget so a pending status completes.
        if not preserved:
            deadline = client.deadline
            client.deadline = time.monotonic() + 45
            verify_base = base_sha is not None and result.reason not in {
                "stale_evaluation",
                "evidence_error",
                "shared_head",
            }
            try:
                try:
                    client.set_status(
                        pr,
                        result.conclusion,
                        result.title,
                        run_url,
                        base_sha=base_sha,
                        verify_base=verify_base,
                    )
                    # Repair a success if a peer PR appeared between preflight and write.
                    if result.conclusion == "success":
                        client.deadline = time.monotonic() + 45
                        try:
                            if client.shared_head(pr):
                                result = shared_head_result()
                        except TargetSelectionError as error:
                            result = evidence_error(error)
                        if result.conclusion != "success":
                            client.deadline = time.monotonic() + 45
                            client.set_status(
                                pr, result.conclusion, result.title, run_url
                            )
                except PublicationBaseError as error:
                    retry = error.changed
                    result = (
                        stale_result(attempt == 0) if retry else evidence_error(error)
                    )
                    # Verification can consume the whole deadline. The fallback
                    # status write needs its own bounded budget and no second base read.
                    client.deadline = time.monotonic() + 45
                    client.set_status(pr, result.conclusion, result.title, run_url)
            finally:
                client.deadline = deadline

        base_note = f"\n\nBase: `{base_sha[:12]}`" if base_sha else ""
        summary = f"## {STATUS_CONTEXT} — PR #{number}\n\n**{result.title}**\n\n{result.summary}{base_note}\n"
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as stream:
                stream.write(summary)
        if result.reason in {"unknown", "evidence_error"}:
            # Keep bounded, credential-redacted diagnostics in job logs.
            secrets = (
                os.getenv("GH_TOKEN"),
                os.getenv("GITHUB_TOKEN"),
            )
            diagnostic = {
                "pr": number,
                "base": base_sha[:12] if base_sha else "",
                "verdict": result.reason,
                "reason": _public_prose(result.summary, secrets, limit=800),
            }
            print("Bot gate diagnostic: " + json.dumps(diagnostic, ensure_ascii=True))
        print(f"PR #{number}: {result.reason} ({result.conclusion})")
        if not retry or attempt == 1:
            return result
        try:
            _remaining(client.deadline, 1)
        except TargetSelectionError:
            return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--head-sha", default="")
    parser.add_argument("--event-name", default="")
    parser.add_argument("--comment-action", default="")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo) or args.pr <= 0:
        parser.error("Invalid repository or PR")
    head_sha = args.head_sha.strip()
    if head_sha and not re.fullmatch(r"[0-9a-f]{40}", head_sha):
        parser.error("Invalid head SHA")
    # Normal publication exits 0 even when the published status is failure
    # (e.g. "/bot run" required), so the workflow job does not leave a stale
    # red alert after a later bot reply turns the status green. Publication
    # errors propagate and fail the job non-zero.
    run_pr(
        Client(args.repo, timeout=540),
        args.pr,
        expected_head=head_sha or None,
        event_name=args.event_name.strip(),
        comment_action=args.comment_action.strip(),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
