"""Integration preflight recognizes only the existing explicit qualification guards."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "moe_ep/_sm120_prerequisites.py"
_SPEC = importlib.util.spec_from_file_location("sm120_runtime_prerequisites", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def fail(message):
    def call(*args):
        raise RuntimeError(message)

    return call


def test_qualified_environment_checks_guard_and_topology():
    seen = []
    assert (
        _MODULE.prerequisite_reason(
            lambda: seen.append("guard"), lambda d, r: seen.append((d, r)), 2
        )
        is None
    )
    assert seen == ["guard", (2, 0)]


def test_nvshmem_guard_marks_unqualified_environment():
    reason = _MODULE.prerequisite_reason(
        fail(
            "The NCCL-only MegaMoE runtime cannot use a process that already loads NVSHMEM. Loaded modules=[]"
        ),
        lambda *args: pytest.fail("topology must not run after a rejected guard"),
        0,
    )
    assert "NVSHMEM" in reason


def test_unknown_numa_is_a_prerequisite_failure():
    reason = _MODULE.prerequisite_reason(
        lambda: None,
        fail(
            "CUDA device 0 (000f:01:00.0) has unknown NUMA node -1; hybrid transport fails closed"
        ),
        0,
    )
    assert "NUMA node -1" in reason


@pytest.mark.parametrize(
    "message",
    [
        "CUDA error: illegal memory access",
        "unknown NUMA node -1",
    ],
)
def test_unrelated_failures_are_not_skipped(message):
    with pytest.raises(RuntimeError, match=message):
        _MODULE.prerequisite_reason(lambda: None, fail(message), 0)


def test_no_dist_has_no_prerequisite_reason(monkeypatch):
    monkeypatch.setenv("MEGA_NO_DIST", "1")
    assert _MODULE.runtime_prerequisite_reason(0) is None
