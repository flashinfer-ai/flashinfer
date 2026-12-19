# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regression for the USE_DIFF_OF_SQUARES LayerNorm variance path (issue #11029).

``include/flashinfer/norm.cuh`` computes the single-pass variance as
``E[x^2] - E[x]^2`` and feeds it into ``rsqrtf(variance + eps)``.  With float32
accumulation (and nvcc's default FMA contraction) this difference can go
negative from catastrophic cancellation even for a finite constant vector,
which makes ``rsqrtf`` return NaN and poisons the whole normalized row.  The
fix clamps the variance to zero before the reciprocal square root.

The CUDA kernel is not reachable from the Python API (the host wrapper keeps
``use_diff_of_squares = false``), so this module is an illustrative CPU model
of the float32 arithmetic rather than a bit-exact copy: its sequential
accumulation and Python double-precision reciprocal differ from the kernel's
reduction tree and ``rsqrtf``. The GPU regression in
``tests/norm/test_layernorm_diff_of_squares_clamp_gpu.py`` exercises the real
kernel. This CPU module only demonstrates the numerical invariant: the
un-clamped formula can produce a negative variance, while clamping to zero
keeps the result finite.
"""

import math

import numpy as np
import pytest

EPS = 1e-5


def _single_pass_variance(values, eps=EPS, clamp=False):
    """Illustrate norm.cuh:979-994 in float32.

    Returns ``(variance, rsqrt)``.  Accumulation is done in numpy.float32 to
    mirror the CUDA float32 local sums; a clamp is applied only when requested.
    """
    f = np.float32
    x = np.asarray(values, dtype=f)
    n = f(x.size)
    # local_sum / local_var_sum accumulate in float32, like the kernel.
    local_sum = f(0.0)
    local_var_sum = f(0.0)
    for v in x:
        local_sum = f(local_sum + v)
        local_var_sum = f(local_var_sum + f(v * v))

    mean = f(local_sum / n)
    variance = f(f(local_var_sum / n) - f(mean * mean))  # E[x^2] - E[x]^2
    if clamp:
        variance = f(max(variance, f(0.0)))  # mirrors fmaxf(variance, 0.0f)
    # A negative variance is exactly the buggy case: rsqrtf(variance + eps)
    # would be NaN.  Report it as NaN rather than raising, mirroring the GPU.
    if float(variance) + eps < 0.0:
        return float(variance), float("nan")
    rsqrt = 1.0 / math.sqrt(float(variance) + eps)
    return float(variance), rsqrt


@pytest.mark.cpu_only
def test_unclamped_variance_can_go_negative():
    """Illustrative: the raw E[x^2]-E[x]^2 can be < 0 in float32."""
    negative_cases = 0
    for val in (10000.1, 100000.2, 1000.3):
        for n in (3, 8, 16):
            var, _ = _single_pass_variance([val] * n, clamp=False)
            if var < 0.0:
                negative_cases += 1
    assert negative_cases > 0, "expected catastrophic cancellation on constant inputs"


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "values",
    [
        [10000.1] * 3,
        [10000.1] * 8,
        [100000.2] * 16,
        [1.0] * 8,  # normal control: variance ~ 0, rsqrt finite
        list(np.linspace(-5.0, 5.0, 16)),  # genuine spread
    ],
)
def test_clamped_variance_yields_finite_rsqrt(values):
    """The clamped formula (the fix) must always give a finite rsqrt."""
    var, rsqrt = _single_pass_variance(values, clamp=True)
    assert var >= 0.0
    assert math.isfinite(rsqrt), f"rsqrt not finite for variance={var}"
    assert rsqrt > 0.0
    # eps is the floor: rsqrt <= 1/sqrt(eps)
    assert rsqrt <= 1.0 / math.sqrt(EPS) + 1e-6
