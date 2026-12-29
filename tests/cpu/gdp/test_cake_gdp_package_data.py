"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

The package data of the Cake GDP backend (no GPU).  ``include-package-data`` is false, so a wheel ships only the
files that the package's ``[tool.setuptools.package-data]`` patterns match.  The backend reads its data files from
the installed package: ``build.json`` and ``csrc/`` for its programs, ``cake_gdp_qk_l2norm.cu`` for the L2-norm
kernel, and ``cake_gdp_zx_probe.cu``, which ``_zx_probe.py`` compiles on the first routed call.
"""

from __future__ import annotations

import glob
import tomllib
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3]
_PACKAGE = "flashinfer.cake_gdp_backend"
_PACKAGE_DIR = _ROOT / "flashinfer" / "cake_gdp_backend"


def _patterns() -> list[str]:
    pyproject = _ROOT / "pyproject.toml"
    if not pyproject.is_file():
        pytest.skip("pyproject.toml is only available in source-tree test runs")
    package_data = tomllib.loads(pyproject.read_text(encoding="utf-8"))["tool"][
        "setuptools"
    ]["package-data"]
    return package_data[_PACKAGE]


def _shipped() -> set[str]:
    """The files the patterns select, as setuptools expands them (recursive glob in the package directory)."""
    shipped = set()
    for pattern in _patterns():
        for name in glob.glob(str(_PACKAGE_DIR / pattern), recursive=True):
            path = Path(name)
            if path.is_file():
                shipped.add(path.relative_to(_PACKAGE_DIR).as_posix())
    return shipped


def _data_files() -> set[str]:
    """The package's files other than Python sources, dotfiles and local build outputs (aot/, __pycache__/)."""
    files = set()
    for path in _PACKAGE_DIR.rglob("*"):
        rel = path.relative_to(_PACKAGE_DIR)
        if not path.is_file() or path.suffix in (".py", ".pyc"):
            continue
        if any(p.startswith(".") or p in ("aot", "__pycache__") for p in rel.parts):
            continue
        files.add(rel.as_posix())
    return files


def test_every_data_file_is_package_data():
    missing = sorted(_data_files() - _shipped())
    assert not missing, f"{_PACKAGE} files a wheel would omit: {missing}"


def test_the_zx_probe_source_is_package_data():
    assert "cake_gdp_zx_probe.cu" in _shipped()
