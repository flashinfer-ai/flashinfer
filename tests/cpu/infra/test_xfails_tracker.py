"""CPU tests for scripts/infra/xfails_tracker.py."""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TRACKER_PATH = REPO_ROOT / "scripts" / "infra" / "xfails_tracker.py"


def _load_tracker():
    name = "_test_xfails_tracker"
    spec = importlib.util.spec_from_file_location(name, TRACKER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


@pytest.fixture
def tracker():
    module = _load_tracker()
    yield module
    sys.modules.pop("_test_xfails_tracker", None)


def _collect_from_source(tracker, source: str):
    tree = ast.parse(source, filename="test_sample.py")
    collector = tracker.XFailCollector("test_sample.py")
    collector.visit(tree)
    return collector.xfails


@pytest.mark.cpu_only
def test_collects_xfail_decorators_and_runtime_on_async_tests(tracker):
    source = """
import pytest

@pytest.mark.xfail(reason="async bug", strict=True)
async def test_async_xfail_decorator():
    pass

@pytest.mark.xfail
async def test_async_xfail_bare_decorator():
    pass

async def test_async_runtime_xfail():
    pytest.xfail("runtime async xfail")
"""
    xfails = _collect_from_source(tracker, source)

    assert len(xfails) == 3

    assert xfails[0].test_name == "test_async_xfail_decorator"
    assert xfails[0].reason == "async bug"
    assert xfails[0].strict is True
    assert xfails[0].xfail_type == "decorator"

    assert xfails[1].test_name == "test_async_xfail_bare_decorator"
    assert xfails[1].reason == "No reason provided"
    assert xfails[1].condition is None
    assert xfails[1].strict is None
    assert xfails[1].xfail_type == "decorator"

    assert xfails[2].test_name == "test_async_runtime_xfail"
    assert xfails[2].reason == "runtime async xfail"
    assert xfails[2].xfail_type == "runtime"


@pytest.mark.cpu_only
def test_collects_bare_xfail_mark_in_pytest_param(tracker):
    source = """
import pytest

@pytest.mark.parametrize(
    "value",
    [
        pytest.param(1, marks=pytest.mark.xfail),
        pytest.param(2, marks=[pytest.mark.skip, pytest.mark.xfail]),
        pytest.param(3, marks=(pytest.mark.xfail,)),
    ],
)
def test_sync_param_bare_xfail(value):
    pass

@pytest.mark.parametrize(
    "value",
    [
        pytest.param(4, marks=pytest.mark.xfail),
    ],
)
async def test_async_param_bare_xfail(value):
    pass
"""
    xfails = _collect_from_source(tracker, source)

    assert len(xfails) == 4
    assert [
        (x.test_name, x.reason, x.condition, x.strict, x.xfail_type) for x in xfails
    ] == [
        ("test_sync_param_bare_xfail", "No reason provided", None, None, "parameter"),
        ("test_sync_param_bare_xfail", "No reason provided", None, None, "parameter"),
        ("test_sync_param_bare_xfail", "No reason provided", None, None, "parameter"),
        ("test_async_param_bare_xfail", "No reason provided", None, None, "parameter"),
    ]


@pytest.mark.cpu_only
def test_preserves_sync_decorators_and_called_param_marks(tracker):
    source = """
import pytest

@pytest.mark.xfail(reason="sync decorator")
def test_sync_xfail():
    pass

@pytest.mark.parametrize(
    "value",
    [
        pytest.param(1, marks=pytest.mark.xfail(reason="called single")),
        pytest.param(
            2,
            marks=[pytest.mark.xfail(condition=True, reason="called list", strict=False)],
        ),
    ],
)
async def test_async_param_called_xfail(value):
    pass
"""
    xfails = _collect_from_source(tracker, source)

    assert len(xfails) == 3
    assert [
        (x.test_name, x.reason, x.condition, x.strict, x.xfail_type) for x in xfails
    ] == [
        ("test_sync_xfail", "sync decorator", None, None, "decorator"),
        (
            "test_async_param_called_xfail",
            "called single",
            None,
            None,
            "parameter",
        ),
        (
            "test_async_param_called_xfail",
            "called list",
            "True",
            False,
            "parameter",
        ),
    ]
