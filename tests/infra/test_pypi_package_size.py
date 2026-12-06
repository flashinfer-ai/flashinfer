"""Tests for the PyPI package size alert.

`scripts/infra/check_pypi_package_size.py` runs in
`.github/workflows/pypi-package-size.yml` on the flashinfer-python sdist and
wheel of each Nightly Release run. It must stay quiet below the warning
threshold, warn (noting the release wheel is smaller) from it, request a
release-equivalent build from the release-build threshold and report that
measurement, and fail when an alert cannot be delivered.
"""

import importlib.util
import io
import json
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "infra" / "check_pypi_package_size.py"
MIB = 1024 * 1024
NIGHTLY_WHEEL = "flashinfer_python-0.7.6.dev20261201-py3-none-any.whl"
NIGHTLY_SDIST = "flashinfer_python-0.7.6.dev20261201.tar.gz"
RELEASE_WHEEL = "flashinfer_python-0.7.6-py3-none-any.whl"
RELEASE_SDIST = "flashinfer_python-0.7.6.tar.gz"
SMALLER_NOTE = "release wheel is a bit smaller"


@pytest.fixture(scope="module")
def size_check():
    spec = importlib.util.spec_from_file_location("check_pypi_package_size", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sparse_file(path: pathlib.Path, mib: float) -> None:
    with open(path, "wb") as fh:
        fh.truncate(int(mib * MIB))


@pytest.fixture
def nightly(tmp_path):
    def make(wheel_mib: float, sdist_mib: float = 50) -> pathlib.Path:
        d = tmp_path / "nightly"
        d.mkdir()
        _sparse_file(d / NIGHTLY_WHEEL, wheel_mib)
        _sparse_file(d / NIGHTLY_SDIST, sdist_mib)
        # Not uploaded to PyPI by release.yml; must not be measured.
        _sparse_file(d / "flashinfer_cubin-0.7.6-py3-none-any.whl", 900)
        return d

    return make


@pytest.fixture
def release(tmp_path):
    def make(wheel_mib: float, sdist_mib: float = 50) -> pathlib.Path:
        d = tmp_path / "release"
        d.mkdir()
        _sparse_file(d / RELEASE_WHEEL, wheel_mib)
        _sparse_file(d / RELEASE_SDIST, sdist_mib)
        return d

    return make


class FakeSlack:
    def __init__(self, response=None):
        self.requests = []
        self.response = response or {"ok": True}

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        return io.BytesIO(json.dumps(self.response).encode())

    @property
    def texts(self):
        return [json.loads(r.data)["text"] for r in self.requests]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name in (
        "GITHUB_STEP_SUMMARY",
        "GITHUB_OUTPUT",
        "GITHUB_RUN_ID",
        "SLACK_BOT_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")


def _run(size_check, nightly_dir, slack, *extra):
    argv = [
        "--nightly-dist-dir",
        str(nightly_dir),
        "--slack-channel",
        "C123",
        *extra,
    ]
    return size_check.main(argv, urlopen=slack)


def test_below_threshold_does_not_post(size_check, nightly):
    slack = FakeSlack()
    assert _run(size_check, nightly(249.9), slack) == 0
    assert slack.requests == []


@pytest.mark.parametrize("wheel_mib", [250, 274.9])
def test_warning_notes_release_wheel_is_smaller(size_check, nightly, wheel_mib):
    slack = FakeSlack()
    assert _run(size_check, nightly(wheel_mib), slack) == 0
    (request,) = slack.requests
    assert request.full_url == size_check.SLACK_POST_URL
    assert request.get_header("Authorization") == "Bearer xoxb-test"
    payload = json.loads(request.data)
    assert payload["channel"] == "C123"
    text = payload["text"]
    assert "250 MiB warning threshold" in text
    assert NIGHTLY_WHEEL in text
    assert SMALLER_NOTE in text
    assert "flashinfer_cubin" not in text


@pytest.mark.parametrize(
    ("wheel_mib", "expected"), [(274.9, "false"), (275, "true"), (310, "true")]
)
def test_decide_requests_release_build_from_275(
    size_check, nightly, tmp_path, monkeypatch, wheel_mib, expected
):
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    slack = FakeSlack()
    assert _run(size_check, nightly(wheel_mib), slack, "--decide") == 0
    assert output.read_text() == f"release_build={expected}\n"
    assert slack.requests == []


def test_release_measurement_is_reported(size_check, nightly, release):
    slack = FakeSlack()
    rel = release(258.0)
    assert _run(size_check, nightly(280), slack, "--release-dist-dir", str(rel)) == 0
    (text,) = slack.texts
    assert "Release-equivalent build" in text
    assert "accurate measurement" in text
    assert f"`{RELEASE_WHEEL}`: 258.0 MiB" in text
    assert "Largest release file: 258.0 MiB, 42.0 MiB below the 300 MiB limit." in text
    # The exact measurement replaces the "release wheel is smaller" estimate.
    assert SMALLER_NOTE not in text


def test_release_over_limit_headline(size_check, nightly, release):
    slack = FakeSlack()
    rel = release(301)
    assert _run(size_check, nightly(320), slack, "--release-dist-dir", str(rel)) == 0
    (text,) = slack.texts
    assert text.startswith(":rotating_light:")
    assert f"release-equivalent `{RELEASE_WHEEL}` is 301.0 MiB" in text
    assert "will be rejected" in text


def test_nightly_over_limit_but_release_under(size_check, nightly, release):
    slack = FakeSlack()
    rel = release(285)
    assert _run(size_check, nightly(305), slack, "--release-dist-dir", str(rel)) == 0
    (text,) = slack.texts
    assert "Nightly flashinfer-python is over the 300 MiB" in text
    assert "will be rejected" not in text
    assert "15.0 MiB below the 300 MiB limit" in text


def test_release_build_failure_is_reported(size_check, nightly):
    slack = FakeSlack()
    assert _run(size_check, nightly(280), slack, "--release-build-failed") == 0
    (text,) = slack.texts
    assert "release-equivalent build failed" in text


def test_dry_run_does_not_post(size_check, nightly):
    slack = FakeSlack()
    assert _run(size_check, nightly(260), slack, "--dry-run") == 0
    assert slack.requests == []


def test_missing_token_fails_when_alert_is_due(size_check, nightly, monkeypatch):
    monkeypatch.delenv("SLACK_BOT_TOKEN")
    assert _run(size_check, nightly(260), FakeSlack()) == 1


def test_slack_error_fails(size_check, nightly):
    slack = FakeSlack({"ok": False, "error": "not_in_channel"})
    with pytest.raises(RuntimeError, match="not_in_channel"):
        _run(size_check, nightly(260), slack)


def test_no_package_files_fails(size_check, tmp_path):
    assert _run(size_check, tmp_path, FakeSlack()) == 1


def test_empty_release_dir_fails(size_check, nightly, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    args = ("--release-dist-dir", str(empty))
    assert _run(size_check, nightly(280), FakeSlack(), *args) == 1


def test_report_goes_to_step_summary(size_check, nightly, monkeypatch, tmp_path):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    argv = ["--commit", "0123456789abcdef", "--nightly-run-url", "https://x/run/1"]
    assert _run(size_check, nightly(120), FakeSlack(), *argv) == 0
    text = summary.read_text()
    assert "within budget" in text
    assert SMALLER_NOTE not in text
    assert "main @ `0123456789ab`" in text
    assert "<https://x/run/1|nightly run>" in text
