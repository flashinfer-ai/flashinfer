#!/usr/bin/env python3
"""Compare provider_runtime_stack with the vLLM and SGLang pins.

CuTe-DSL provider objects load only on the exact apache-tvm-ffi /
nvidia-cutlass-dsl versions they were built with, so a stack no serving engine
installs ships objects nobody loads. Exits 1 when the configured stack matches
neither engine, and warns when it matches only one. A fetch failure is a
warning: the check guards the release, it is not a dependency of it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

ENGINE_PIN_SOURCES = {
    "vLLM": "https://raw.githubusercontent.com/vllm-project/vllm/main/requirements/cuda.txt",
    "SGLang": "https://raw.githubusercontent.com/sgl-project/sglang/main/python/pyproject.toml",
}
_PIN = re.compile(
    r"""^\s*["']?(?P<name>apache-tvm-ffi|nvidia-cutlass-dsl)(?:\[[^\]]*\])?"""
    r"""\s*==\s*(?P<version>[0-9][A-Za-z0-9.+-]*)""",
    re.MULTILINE,
)


def parse_engine_pins(text: str) -> dict[str, str]:
    """Exact ``==`` pins of the stack packages in a requirements or pyproject file."""
    return {m.group("name"): m.group("version") for m in _PIN.finditer(text)}


def compare(
    stack: dict[str, str], engine_pins: dict[str, dict[str, str]]
) -> tuple[list[str], list[str]]:
    """Return (engines whose pins equal ``stack``, one line per difference)."""
    matching, differences = [], []
    for engine, pins in engine_pins.items():
        diffs = [
            f"{engine}: {package} pinned {pins.get(package, 'unpinned')}, "
            f"provider stack {version}"
            for package, version in stack.items()
            if pins.get(package) != version
        ]
        if diffs:
            differences.extend(diffs)
        else:
            matching.append(engine)
    return matching, differences


def _fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=repo_root / "ci" / "cuda-versions.json"
    )
    args = parser.parse_args()
    stack = json.loads(args.config.read_text(encoding="utf-8"))[
        "provider_runtime_stack"
    ]

    engine_pins = {}
    for engine, url in ENGINE_PIN_SOURCES.items():
        try:
            engine_pins[engine] = parse_engine_pins(_fetch(url))
        except OSError as error:
            print(f"::warning::could not read {engine} pins from {url}: {error}")
    if not engine_pins:
        return 0

    matching, differences = compare(stack, engine_pins)
    print(f"provider_runtime_stack: {stack}")
    for engine, pins in engine_pins.items():
        print(f"{engine} pins: {pins}")
    if not matching:
        print(
            "::error::provider_runtime_stack matches no serving engine, so no "
            "CuTe-DSL provider object would load there:\n  " + "\n  ".join(differences)
        )
        return 1
    if differences:
        print(
            "::warning::provider_runtime_stack differs from some engine pins:\n  "
            + "\n  ".join(differences)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
