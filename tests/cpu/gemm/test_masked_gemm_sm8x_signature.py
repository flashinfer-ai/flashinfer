# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The SM8x masked GEMM takes the SM100 entry's ``dict(locals())``: their parameters must match.

No GPU lane runs the SM8x kernel, and ``**problem`` hides a mismatch from static checks.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

KERNELS = Path(__file__).parents[3] / "flashinfer/gemm/kernels"


def _params(file, name):
    tree = ast.parse((KERNELS / file).read_text())
    (fn,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    a = fn.args
    assert not (a.posonlyargs or a.vararg or a.kwarg), name  # keyword-callable only
    return [p.arg for p in a.args + a.kwonlyargs]


def test_sm8x_masked_gemm_signature_matches_sm100():
    assert _params(
        "grouped_gemm_masked_sm8x.py", "sm8x_get_cute_dsl_compiled_masked_gemm_kernel"
    ) == _params(
        "grouped_gemm_masked_blackwell.py", "get_cute_dsl_compiled_masked_gemm_kernel"
    )
