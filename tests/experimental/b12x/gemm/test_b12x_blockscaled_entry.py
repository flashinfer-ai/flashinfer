"""The core entry point ``flashinfer.b12x_blockscaled``: experimental marking,
the one-time ExperimentalWarning, and delegation to the B12X implementation."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytest.importorskip("flashinfer")
pytest.importorskip("cutlass", reason="needs the b12x extras (CuTe DSL)")


def test_mm_nvfp4_input_is_marked_experimental():
    from flashinfer.b12x_blockscaled import mm_nvfp4_input

    assert getattr(mm_nvfp4_input, "is_experimental", False) is True


def test_calling_is_the_opt_in_warns_once_and_delegates():
    # A fresh process: the warning is emitted once per decorated function.
    code = (
        "import warnings\n"
        "import b12x.gemm.blockscaled.api as api\n"
        "from flashinfer.api_logging import ExperimentalWarning\n"
        "from flashinfer.b12x_blockscaled import mm_nvfp4_input\n"
        "calls = []\n"
        "def fake(values, scales, rhs, *, plan, out, workspace, stream):\n"
        "    calls.append((values, scales, rhs, plan, out, workspace, stream))\n"
        "    return 'result'\n"
        "api.mm_nvfp4_input = fake\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    for _ in range(2):\n"
        "        assert mm_nvfp4_input(1, 2, 3, plan=4, out=5) == 'result'\n"
        "hits = [w for w in caught if issubclass(w.category, ExperimentalWarning)]\n"
        "assert len(hits) == 1, [str(w.message) for w in caught]\n"
        "assert calls == [(1, 2, 3, 4, 5, None, None)] * 2, calls\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
