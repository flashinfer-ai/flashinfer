"""Verify build-only root modules ship in sdists but not in wheels."""

from __future__ import annotations

import pathlib
import tarfile
import tomllib
import zipfile

import pytest
from setuptools import build_meta

_ROOT = pathlib.Path(__file__).resolve().parents[3]


def test_build_modules_excluded_from_py_modules_and_listed_in_manifest() -> None:
    pyproject = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    py_modules = pyproject["tool"]["setuptools"]["py-modules"]
    assert "_flashinfer_filelock" in py_modules
    assert "build_backend" not in py_modules
    assert "build_utils" not in py_modules

    manifest_lines = {
        line.strip()
        for line in (_ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    included = set()
    for line in manifest_lines:
        parts = line.split()
        if parts[0] == "include":
            included.update(parts[1:])
    assert {"build_backend.py", "build_utils.py"}.issubset(included)


def test_sdist_and_wheel_include_expected_top_level_modules(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pyproject = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    py_modules = pyproject["tool"]["setuptools"]["py-modules"]
    manifest = (_ROOT / "MANIFEST.in").read_text(encoding="utf-8")

    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    (pkg_dir / "pyproject.toml").write_text(
        "[build-system]\n"
        'requires = ["setuptools>=77"]\n'
        'build-backend = "build_backend"\n'
        'backend-path = ["."]\n\n'
        "[project]\n"
        'name = "flashinfer-python"\n'
        'version = "0.0.0"\n\n'
        "[tool.setuptools]\n"
        "include-package-data = false\n"
        f"py-modules = {py_modules!r}\n\n"
        "[tool.setuptools.packages.find]\n"
        'include = ["flashinfer*"]\n',
        encoding="utf-8",
    )
    (pkg_dir / "MANIFEST.in").write_text(manifest, encoding="utf-8")
    (pkg_dir / "build_backend.py").write_text(
        "from setuptools import build_meta as orig\n"
        "build_wheel = orig.build_wheel\n"
        "build_sdist = orig.build_sdist\n",
        encoding="utf-8",
    )
    (pkg_dir / "build_utils.py").write_text("VALUE = 1\n", encoding="utf-8")
    (pkg_dir / "_flashinfer_filelock.py").write_text("VALUE = 1\n", encoding="utf-8")
    (pkg_dir / "flashinfer").mkdir()
    (pkg_dir / "flashinfer" / "__init__.py").write_text("", encoding="utf-8")

    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    monkeypatch.chdir(pkg_dir)
    sdist_name = build_meta.build_sdist(str(dist_dir))
    wheel_name = build_meta.build_wheel(str(dist_dir))

    with tarfile.open(dist_dir / sdist_name) as tf:
        sdist_entries = {pathlib.PurePosixPath(name).name for name in tf.getnames()}
    assert {"build_backend.py", "build_utils.py", "_flashinfer_filelock.py"}.issubset(
        sdist_entries
    )

    with zipfile.ZipFile(dist_dir / wheel_name) as zf:
        wheel_entries = set(zf.namelist())
    assert "_flashinfer_filelock.py" in wheel_entries
    assert "build_backend.py" not in wheel_entries
    assert "build_utils.py" not in wheel_entries
