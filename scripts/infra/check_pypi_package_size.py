#!/usr/bin/env python3
"""Warn in Slack before the flashinfer-python PyPI files reach the size limit.

PyPI rejects any file larger than the project's per-file limit, and a release
that hits it fails at upload time. The default limit is 100 MiB; PyPI raised
flashinfer-python's to 300 MiB at our request (docs/development/jit_and_build.md,
"PyPI file size limit").

`.github/workflows/pypi-package-size.yml` runs this after every Nightly Release
run on main, on the flashinfer-python sdist and wheel that run built. The
nightly is a conservative stand-in for the release: its sdist matches the one
release.yml uploads, and its wheel is larger, because only release builds set
FLASHINFER_WHEEL_EXCLUDE_EXPERIMENTAL_SOURCES=1. So:

* below --warn-mib (250): sizes go to the job summary only;
* from --warn-mib: post a warning to Slack, noting that the release wheel is
  somewhat smaller than the nightly wheel;
* from --release-build-mib (275): the workflow also builds the sdist and wheel
  exactly as release.yml does and passes them as --release-dist-dir, and the
  alert reports that measurement as the accurate one.

Sizes are MiB (2**20 bytes), the unit PyPI file size limits are set in.

Usage:
    # Decide whether a release-equivalent build is needed (GitHub output
    # release_build=true|false); prints the report, posts nothing.
    python scripts/infra/check_pypi_package_size.py --nightly-dist-dir nightly \
        --decide

    # Report, and alert Slack when the nightly reached the warning threshold.
    python scripts/infra/check_pypi_package_size.py --nightly-dist-dir nightly \
        [--release-dist-dir release | --release-build-failed] \
        --slack-channel C09AY3CNFEK

SLACK_BOT_TOKEN must hold a bot token with chat:write that is a member of the
channel. Without --slack-channel, or with --dry-run, the message is only
printed. A failed Slack post exits non-zero so a broken alert is visible.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

MIB = 1024 * 1024
SLACK_POST_URL = "https://slack.com/api/chat.postMessage"
# The files release.yml uploads to PyPI: the flashinfer-python sdist and wheel.
PACKAGE_GLOBS = ("flashinfer_python-*.whl", "flashinfer_python-*.tar.gz")


@dataclass(frozen=True)
class PackageFile:
    name: str
    size: int

    @property
    def mib(self) -> float:
        return self.size / MIB


@dataclass(frozen=True)
class Thresholds:
    warn_mib: float = 250.0
    release_build_mib: float = 275.0
    limit_mib: float = 300.0


def find_package_files(dist_dir: pathlib.Path) -> list[PackageFile]:
    paths = sorted({p for pattern in PACKAGE_GLOBS for p in dist_dir.glob(pattern)})
    return [PackageFile(p.name, p.stat().st_size) for p in paths]


def largest(files: list[PackageFile]) -> PackageFile:
    return max(files, key=lambda f: f.size)


def _file_lines(files: list[PackageFile]) -> list[str]:
    return [
        f"• `{f.name}`: {f.mib:.1f} MiB ({f.size:,} bytes)"
        for f in sorted(files, key=lambda f: f.size, reverse=True)
    ]


def _headline(
    nightly: PackageFile,
    release: Optional[PackageFile],
    t: Thresholds,
) -> str:
    if release is not None and release.mib >= t.limit_mib:
        return (
            f":rotating_light: *flashinfer-python is over the {t.limit_mib:g} MiB "
            f"PyPI file limit*: the release-equivalent `{release.name}` is "
            f"{release.mib:.1f} MiB. The next release upload will be rejected."
        )
    if nightly.mib >= t.limit_mib:
        return (
            f":rotating_light: *Nightly flashinfer-python is over the "
            f"{t.limit_mib:g} MiB PyPI file limit*: `{nightly.name}` is "
            f"{nightly.mib:.1f} MiB."
        )
    if nightly.mib >= t.warn_mib:
        return (
            f":warning: *Nightly flashinfer-python reached the {t.warn_mib:g} MiB "
            f"warning threshold*: `{nightly.name}` is {nightly.mib:.1f} MiB, "
            f"{t.limit_mib - nightly.mib:.1f} MiB below the {t.limit_mib:g} MiB "
            "PyPI file limit. Please prioritize reducing the package size."
        )
    return (
        f":white_check_mark: Nightly flashinfer-python is within budget: largest "
        f"file `{nightly.name}` is {nightly.mib:.1f} MiB (warning at "
        f"{t.warn_mib:g} MiB, PyPI limit {t.limit_mib:g} MiB)."
    )


def _release_section(
    release_files: Optional[list[PackageFile]],
    release_build_failed: bool,
    t: Thresholds,
) -> list[str]:
    if release_files:
        top = largest(release_files)
        if top.mib >= t.limit_mib:
            verdict = f"over the {t.limit_mib:g} MiB limit."
        else:
            verdict = (
                f"{t.limit_mib - top.mib:.1f} MiB below the {t.limit_mib:g} MiB limit."
            )
        return [
            "*Release-equivalent build* (built as `release.yml` uploads it to "
            "PyPI; this is the accurate measurement):",
            *_file_lines(release_files),
            f"Largest release file: {top.mib:.1f} MiB, {verdict}",
        ]
    if release_build_failed:
        return [
            f"_The nightly is at or above {t.release_build_mib:g} MiB, but the "
            "release-equivalent build failed, so only the nightly sizes are "
            "available. See the size check run._"
        ]
    return [
        "_The release wheel is a bit smaller than this nightly wheel: release "
        "builds leave out the experimental kernel sources. The sdist is the same. "
        f"From {t.release_build_mib:g} MiB, a release-equivalent build is run "
        "for an exact measurement._"
    ]


def format_report(
    nightly_files: list[PackageFile],
    t: Thresholds,
    release_files: Optional[list[PackageFile]] = None,
    release_build_failed: bool = False,
    commit: Optional[str] = None,
    nightly_run_url: Optional[str] = None,
    run_url: Optional[str] = None,
) -> str:
    """Slack mrkdwn text; also readable as Markdown in the job summary."""
    nightly = largest(nightly_files)
    release = largest(release_files) if release_files else None
    lines = [_headline(nightly, release, t), "", "*Nightly build*:"]
    lines += _file_lines(nightly_files)
    if nightly.mib >= t.warn_mib or release_files or release_build_failed:
        lines += [""] + _release_section(release_files, release_build_failed, t)
    context = []
    if commit:
        context.append(f"main @ `{commit[:12]}`")
    if nightly_run_url:
        context.append(f"<{nightly_run_url}|nightly run>")
    if run_url:
        context.append(f"<{run_url}|size check run>")
    if context:
        lines += ["", " | ".join(context)]
    return "\n".join(lines)


def post_to_slack(
    token: str,
    channel: str,
    text: str,
    urlopen: Callable = urllib.request.urlopen,
) -> None:
    payload = {"channel": channel, "text": text, "unfurl_links": False}
    request = urllib.request.Request(
        SLACK_POST_URL,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
        },
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    # chat.postMessage answers HTTP 200 with ok=false on errors such as
    # not_in_channel or invalid_auth.
    if not result.get("ok"):
        raise RuntimeError(f"Slack chat.postMessage failed: {result.get('error')}")


def default_run_url() -> Optional[str]:
    server = os.environ.get("GITHUB_SERVER_URL")
    repo = os.environ.get("GITHUB_REPOSITORY")
    run_id = os.environ.get("GITHUB_RUN_ID")
    if server and repo and run_id:
        return f"{server}/{repo}/actions/runs/{run_id}"
    return None


def _append_env_file(name: str, text: str) -> None:
    path = os.environ.get(name)
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text)


def _load(dist_dir: pathlib.Path, what: str) -> list[PackageFile]:
    files = find_package_files(dist_dir)
    if not files:
        print(
            f"error: no flashinfer-python sdist or wheel in {dist_dir} ({what})",
            file=sys.stderr,
        )
    return files


def main(
    argv: Optional[list[str]] = None, urlopen: Callable = urllib.request.urlopen
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--nightly-dist-dir",
        type=pathlib.Path,
        required=True,
        help="Directory with the nightly flashinfer-python sdist and wheel",
    )
    parser.add_argument(
        "--release-dist-dir",
        type=pathlib.Path,
        help="Directory with the release-equivalent sdist and wheel, if built",
    )
    parser.add_argument(
        "--release-build-failed",
        action="store_true",
        help="A release-equivalent build was attempted and failed",
    )
    parser.add_argument("--warn-mib", type=float, default=Thresholds.warn_mib)
    parser.add_argument(
        "--release-build-mib", type=float, default=Thresholds.release_build_mib
    )
    parser.add_argument("--limit-mib", type=float, default=Thresholds.limit_mib)
    parser.add_argument(
        "--decide",
        action="store_true",
        help="Only report whether a release-equivalent build is needed",
    )
    parser.add_argument("--commit", help="Commit the nightly was built from")
    parser.add_argument("--nightly-run-url", help="URL of the nightly run")
    parser.add_argument(
        "--slack-channel",
        help="Slack channel ID to alert; omit to only print the report",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the alert instead of posting it",
    )
    args = parser.parse_args(argv)
    t = Thresholds(args.warn_mib, args.release_build_mib, args.limit_mib)
    if not t.warn_mib <= t.release_build_mib <= t.limit_mib:
        parser.error("thresholds must satisfy warn <= release-build <= limit")
    if args.release_dist_dir and args.release_build_failed:
        parser.error("--release-dist-dir and --release-build-failed conflict")

    nightly_files = _load(args.nightly_dist_dir, "nightly")
    if not nightly_files:
        return 1
    nightly = largest(nightly_files)

    if args.decide:
        needed = nightly.mib >= t.release_build_mib
        print(
            f"Largest nightly file {nightly.name}: {nightly.mib:.1f} MiB; "
            f"release-equivalent build {'needed' if needed else 'not needed'} "
            f"(threshold {t.release_build_mib:g} MiB)."
        )
        _append_env_file(
            "GITHUB_OUTPUT", f"release_build={'true' if needed else 'false'}\n"
        )
        return 0

    release_files = None
    if args.release_dist_dir:
        release_files = _load(args.release_dist_dir, "release-equivalent")
        if not release_files:
            return 1

    report = format_report(
        nightly_files,
        t,
        release_files=release_files,
        release_build_failed=args.release_build_failed,
        commit=args.commit,
        nightly_run_url=args.nightly_run_url,
        run_url=default_run_url(),
    )
    print(report)
    _append_env_file("GITHUB_STEP_SUMMARY", report + "\n")

    if nightly.mib < t.warn_mib:
        return 0
    if not args.slack_channel or args.dry_run:
        print("Threshold reached; Slack alert not sent (dry run or no channel).")
        return 0
    token = os.environ.get("SLACK_BOT_TOKEN", "").strip()
    if not token:
        print(
            "error: threshold reached but SLACK_BOT_TOKEN is not set",
            file=sys.stderr,
        )
        return 1
    post_to_slack(token, args.slack_channel, report, urlopen=urlopen)
    print(f"Posted size alert to Slack channel {args.slack_channel}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
