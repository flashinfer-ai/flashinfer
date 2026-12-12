"""Every ``pytest.mark`` used by the suite must be a real marker.

``pytest`` only fails on an unknown mark when ``--strict-markers`` is on, and
this repo does not set it. A misspelled or invented mark is therefore accepted
silently and never selects or skips anything: the test runs (or not) as if the
decorator were absent. Two files carried ``@pytest.mark.cuda``, which no plugin
and no ``addinivalue_line`` call registers, so it did nothing at all.

This test walks every ``tests/**/*.py`` file, collects ``pytest.mark.<name>``
references, and requires each name to be registered by this repo, built into
pytest, or provided by a plugin the suite depends on. Adding a repo marker
therefore also means registering it where the other markers live -- the same
place the documentation update belongs.
"""

from __future__ import annotations

import ast
import configparser
import re
from pathlib import Path
from typing import Dict, Set

REPO_ROOT = Path(__file__).resolve().parents[3]
TESTS_DIR = REPO_ROOT / "tests"
CONFTEST = REPO_ROOT / "tests" / "conftest.py"
PYTEST_INI = REPO_ROOT / "pytest.ini"
SHARDING_PLUGIN = REPO_ROOT / "scripts" / "infra" / "test_sharding" / "pytest_plugin.py"

#: Marks built into pytest itself.
PYTEST_BUILTIN: Set[str] = {
    "filterwarnings",
    "parametrize",
    "skip",
    "skipif",
    "usefixtures",
    "xfail",
}

#: Marks provided by plugins this suite depends on, so they are legitimately
#: absent from this repo's own registration sites.
PLUGIN_PROVIDED: Set[str] = {
    "timeout",  # pytest-timeout (requirements-test.txt)
    "xdist_group",  # pytest-xdist / the CI sharding runner
}

_CALL_SUFFIX = re.compile(r"\(.*\)$")


def _normalize(name: str) -> str:
    return _CALL_SUFFIX.sub("", name.strip()).strip()


def _markers_from_addinivalue_line(path: Path) -> Set[str]:
    found: Set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "addinivalue_line":
            continue
        args = [
            arg
            for arg in node.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        ]
        if len(args) < 2 or args[0].value != "markers":
            continue
        name = _normalize(args[1].value.split(":", 1)[0])
        if name:
            found.add(name)
    return found


def _markers_from_pytest_ini(path: Path) -> Set[str]:
    parser = configparser.ConfigParser()
    parser.read(path, encoding="utf-8")
    found: Set[str] = set()
    for line in parser.get("pytest", "markers", fallback="").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = _normalize(line.split(":", 1)[0])
        if name:
            found.add(name)
    return found


def registered_markers() -> Set[str]:
    """Markers this repo registers, from all three registration sites."""
    return (
        _markers_from_addinivalue_line(CONFTEST)
        | _markers_from_addinivalue_line(SHARDING_PLUGIN)
        | _markers_from_pytest_ini(PYTEST_INI)
    )


def _marks_in_file(path: Path) -> Set[str]:
    """``pytest.mark.<name>`` references in one file.

    Parsing the AST rather than scanning text keeps a mention inside a
    docstring or comment (this module's own docstring names a bad mark) from
    being reported as a usage.
    """
    # utf-8-sig so a file saved with a byte-order mark still parses; a file we
    # cannot parse must fail the test rather than silently contribute nothing.
    source = path.read_text(encoding="utf-8-sig", errors="ignore")
    if "pytest.mark" not in source:
        return set()  # cheap pre-filter: most files never reference a mark
    tree = ast.parse(source, filename=str(path))
    found: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
            inner = node.value
            if (
                inner.attr == "mark"
                and isinstance(inner.value, ast.Name)
                and inner.value.id == "pytest"
            ):
                found.add(node.attr)
    return found


def collect_used_marks(root: Path = TESTS_DIR) -> Dict[str, Set[Path]]:
    used: Dict[str, Set[Path]] = {}
    for path in sorted(root.rglob("*.py")):
        if not path.is_file():
            continue
        for name in _marks_in_file(path):
            used.setdefault(name, set()).add(path)
    return used


def test_the_scan_sees_this_repo() -> None:
    """A scanner regression must not turn the assertion below into a no-op."""
    used = collect_used_marks()
    assert "parametrize" in used, (
        f"scanner saw {sorted(used)}; it stopped matching pytest.mark entirely"
    )
    repo_marks = set(used) & registered_markers()
    assert len(repo_marks) >= 8, (
        f"only {sorted(repo_marks)} of this repo's markers turned up in tests/; "
        "the scanner or the registration parser broke"
    )


def test_every_used_marker_is_registered_or_provided() -> None:
    known = registered_markers() | PYTEST_BUILTIN | PLUGIN_PROVIDED
    used = collect_used_marks()

    unknown = {name: files for name, files in used.items() if name not in known}
    assert not unknown, "unregistered pytest marks are silently ignored:\n" + "\n".join(
        f"  {name}: "
        + ", ".join(sorted(str(f.relative_to(REPO_ROOT)) for f in files))
        for name in sorted(unknown)
    )
