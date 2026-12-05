"""Run the trusted release admission step without checking out PR code."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
WORKFLOWS = Path(__file__).resolve().parents[3] / ".github/workflows"
REPO = "flashinfer-ai/flashinfer"
FORK = "contributor/flashinfer"
HEAD, MERGE, TAG = (character * 40 for character in "123")


def workflow(name):
    return yaml.safe_load((WORKFLOWS / name).read_text())


def pr_event(label="run-ci", action="labeled"):
    return {
        "action": action,
        "label": {"name": label},
        "pull_request": {
            "base": {"ref": "main", "repo": {"full_name": REPO}},
            "head": {"sha": HEAD, "repo": {"full_name": FORK}},
        },
    }


def admit(tmp_path, kind="wheel", event=None, event_name="pull_request", **overrides):
    event_file = tmp_path / "event.json"
    event_file.write_text(json.dumps(pr_event() if event is None else event))
    output = tmp_path / "output"
    output.unlink(missing_ok=True)
    script = workflow("release-authorize.yml")["jobs"]["authorize"]["steps"][0]["run"]
    env = {
        **os.environ,
        "GITHUB_EVENT_PATH": str(event_file),
        "GITHUB_EVENT_NAME": event_name,
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_REF": "refs/pull/42/merge",
        "GITHUB_SHA": MERGE,
        "GITHUB_OUTPUT": str(output),
        "INPUT_KIND": kind,
        "INPUT_REF": HEAD if kind == "wheel" else MERGE,
        "INPUT_REPOSITORY": FORK if kind == "wheel" else REPO,
        **overrides,
    }
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
    )
    outputs = (
        dict(line.split("=", 1) for line in output.read_text().splitlines())
        if output.exists()
        else {}
    )
    return result, outputs


@pytest.mark.parametrize(
    "kind,label", [("wheel", "run-ci"), ("image", "run-ci-focused")]
)
def test_approved_pr_binds_source_to_the_event(tmp_path, kind, label):
    result, outputs = admit(tmp_path, kind, event=pr_event(label))
    assert result.returncode == 0, result.stderr
    assert outputs == {
        "ref": HEAD if kind == "wheel" else MERGE,
        "repository": FORK if kind == "wheel" else REPO,
    }


@pytest.mark.parametrize(
    "event", [pr_event(action="synchronize"), pr_event(label="bug")]
)
def test_pr_requires_the_approval_label_event(tmp_path, event):
    result, outputs = admit(tmp_path, event=event)
    assert result.returncode != 0
    assert not outputs


@pytest.mark.parametrize(
    "overrides",
    [
        {"INPUT_REF": "f" * 40},
        {"INPUT_REPOSITORY": "attacker/other-source"},
        {"GITHUB_REPOSITORY": FORK},
        {"GITHUB_EVENT_NAME": "pull_request_target"},
    ],
)
def test_caller_cannot_substitute_source_or_event(tmp_path, overrides):
    result, outputs = admit(tmp_path, **overrides)
    assert result.returncode != 0
    assert not outputs


def test_pr_must_target_this_repository_main_or_a_stack_on_main(tmp_path):
    event = pr_event()
    event["pull_request"]["base"]["ref"] = "other"
    result, outputs = admit(tmp_path, event=event)
    assert result.returncode != 0
    assert not outputs
    event["pull_request"]["stack"] = {"base": {"ref": "main"}}
    result, outputs = admit(tmp_path, event=event)
    assert result.returncode == 0, result.stderr
    assert outputs["ref"] == HEAD
    event["pull_request"]["base"]["repo"]["full_name"] = FORK
    result, _ = admit(tmp_path, event=event)
    assert result.returncode != 0


@pytest.mark.parametrize(
    "kind,event_name,ref,allowed",
    [
        ("wheel", "schedule", "refs/heads/main", True),
        ("wheel", "workflow_dispatch", "refs/heads/main", True),
        ("image", "push", "refs/heads/main", True),
        ("image", "workflow_dispatch", "refs/heads/main", True),
        ("wheel", "push", "refs/heads/main", False),
        ("image", "schedule", "refs/heads/main", False),
        ("wheel", "workflow_dispatch", "refs/heads/topic", False),
        ("image", "workflow_dispatch", "refs/heads/topic", False),
        ("nightly", "schedule", "refs/heads/main", True),
        ("nightly", "workflow_dispatch", "refs/heads/main", True),
        ("seed", "push", "refs/heads/main", True),
        ("seed", "workflow_dispatch", "refs/heads/main", True),
        ("nightly", "push", "refs/heads/main", False),
        ("seed", "schedule", "refs/heads/main", False),
        ("qualification", "workflow_dispatch", "refs/heads/main", True),
        ("qualification", "push", "refs/heads/main", False),
        ("qualification", "workflow_dispatch", "refs/heads/topic", False),
    ],
)
def test_main_event_policy(tmp_path, kind, event_name, ref, allowed):
    result, outputs = admit(
        tmp_path,
        kind,
        event={},
        event_name=event_name,
        GITHUB_REF=ref,
        INPUT_REF=MERGE,
        INPUT_REPOSITORY=REPO,
    )
    assert (result.returncode == 0) == allowed, result.stderr
    assert outputs == ({"ref": MERGE, "repository": REPO} if allowed else {})


@pytest.mark.skipif(sys.platform == "win32", reason="stubs a POSIX gh executable")
def test_release_tag_is_bound_to_dispatch_and_resolved_before_building(tmp_path):
    # Only the GitHub tag lookup is stubbed; admission runs its real script.
    stub = tmp_path / "gh"
    stub.write_text(
        f"#!{sys.executable}\nimport json,sys\n"
        f'assert sys.argv[1:] == ["api", "repos/{REPO}/commits/v1.0.0"]\n'
        f'print(json.dumps({{"sha": "{TAG}"}}))\n'
    )
    stub.chmod(0o755)
    result, outputs = admit(
        tmp_path,
        event={"inputs": {"tag": "v1.0.0"}},
        event_name="workflow_dispatch",
        GITHUB_REF="refs/heads/main",
        INPUT_REF="v1.0.0",
        INPUT_REPOSITORY=REPO,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
    )
    assert result.returncode == 0, result.stderr
    assert outputs == {"ref": TAG, "repository": REPO}


def test_release_tag_cannot_differ_from_dispatch(tmp_path):
    result, outputs = admit(
        tmp_path,
        event={"inputs": {"tag": "v1.0.0"}},
        event_name="workflow_dispatch",
        GITHUB_REF="refs/heads/main",
        INPUT_REF="v2.0.0",
        INPUT_REPOSITORY=REPO,
    )
    assert result.returncode != 0
    assert not outputs


@pytest.mark.parametrize("kind", ["nightly", "seed", "qualification"])
def test_main_only_policies_reject_even_approved_pr_events(tmp_path, kind):
    result, outputs = admit(tmp_path, kind)
    assert result.returncode != 0
    assert not outputs


def test_every_release_runner_depends_on_trusted_admission():
    for filename, kind in [
        ("release-build.yml", "wheel"),
        ("release-ci-docker.yml", "image"),
        ("nightly-release.yml", "nightly"),
        ("aot-cache-seed-build.yml", "seed"),
        ("megamoe-batch-invariant-test.yml", "qualification"),
        ("moe-ep-sm107-test.yml", "qualification"),
    ]:
        jobs = workflow(filename)["jobs"]
        authorize = jobs["authorize"]
        assert (
            authorize["uses"] == f"{REPO}/.github/workflows/release-authorize.yml@main"
        )
        assert authorize["with"]["kind"] == kind
        for name, job in jobs.items():
            if name == "authorize":
                continue
            needs = job.get("needs", [])
            needs = [needs] if isinstance(needs, str) else needs
            if name == "setup" or "setup" not in jobs:
                assert "authorize" in needs
                source = "authorize"
            else:
                assert "setup" in needs
                source = "setup"
            checkout = next(
                step
                for step in job["steps"]
                if step.get("uses", "").startswith("actions/checkout@")
            )
            assert checkout["with"]["ref"] == f"${{{{ needs.{source}.outputs.ref }}}}"
            assert (
                checkout["with"]["repository"]
                == f"${{{{ needs.{source}.outputs.repository }}}}"
            )


def test_callers_pin_their_runner_workflows():
    for filename in [
        "release-ci-docker-dispatch.yml",
        "nightly-release-dispatch.yml",
        "aot-cache-seed.yml",
        "megamoe-batch-invariant.yml",
        "moe-ep-sm107.yml",
    ]:
        for job in workflow(filename)["jobs"].values():
            assert "self-hosted" not in str(job.get("runs-on", ""))
            if "uses" in job:
                assert job["uses"].startswith(f"{REPO}/.github/workflows/")
                assert job["uses"].endswith("@main")

    # The image builder must retain the original runner-group workflow identity.
    assert workflow("release-ci-docker-dispatch.yml")["jobs"]["build"]["uses"] == (
        f"{REPO}/.github/workflows/release-ci-docker.yml@main"
    )

    assert workflow("nightly-release-dispatch.yml")["jobs"]["test-nightly-build"][
        "uses"
    ] == (f"{REPO}/.github/workflows/nightly-release.yml@main")
