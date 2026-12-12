#!/usr/bin/env python3
# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Install a cuDNN-FE preview wheel from the GitHub pre-releases of NVIDIA/cudnn-frontend (``v<X.Y.Z>.dev<N>`` tags).

The cuDNN batch-invariant attention tests skip the members the installed cuDNN-FE lacks; PyPI carries releases only, so
this installs the newest nightly (or ``--tag``) to run them. The wheel is installed with ``--no-deps`` over the
environment's own; the chosen tag and the installed version are printed and written to ``--record`` when given.
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import urllib.request

API = "https://api.github.com/repos/NVIDIA/cudnn-frontend/releases?per_page=50"
DEV_TAG = re.compile(r"^v\d+\.\d+\.\d+\.dev\d+$")


def _get(url: str):
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tag",
        default="",
        help="a release tag; default: the newest v*.dev* pre-release",
    )
    ap.add_argument(
        "--python", default=sys.executable, help="the interpreter to install into"
    )
    ap.add_argument(
        "--record",
        default="",
        help="a file to write the tag and installed version to (JSON)",
    )
    args = ap.parse_args()

    releases = json.loads(_get(API))
    if args.tag:
        rel = next((r for r in releases if r["tag_name"] == args.tag), None)
    else:
        rel = next(
            (r for r in releases if r["prerelease"] and DEV_TAG.match(r["tag_name"])),
            None,
        )
    if rel is None:
        print(f"no cuDNN-FE release matching {args.tag or 'v*.dev*'}", file=sys.stderr)
        return 1

    ver = subprocess.check_output(
        [
            args.python,
            "-c",
            "import sys; print(f'{sys.version_info[0]}{sys.version_info[1]}')",
        ],
        text=True,
    ).strip()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(
        platform.machine().lower(), platform.machine().lower()
    )
    want = re.compile(
        rf"-cp{ver}-cp{ver}-manylinux_[0-9_]+_{machine}(\.manylinux_[0-9_]+_{machine})*\.whl$"
    )
    asset = next((a for a in rel["assets"] if want.search(a["name"])), None)
    if asset is None:
        print(f"{rel['tag_name']}: no wheel for cp{ver} / {machine}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, asset["name"])
        with open(path, "wb") as f:
            f.write(_get(asset["browser_download_url"]))
        subprocess.check_call(
            [
                args.python,
                "-m",
                "pip",
                "install",
                "-q",
                "--no-deps",
                "--force-reinstall",
                path,
            ]
        )

    installed = subprocess.check_output(
        [args.python, "-c", "import cudnn; print(cudnn.__version__, cudnn.__file__)"],
        text=True,
    ).strip()
    print(f"cuDNN-FE {rel['tag_name']} installed: {installed}")
    if args.record:
        with open(args.record, "w") as f:
            json.dump({"tag": rel["tag_name"], "installed": installed}, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
