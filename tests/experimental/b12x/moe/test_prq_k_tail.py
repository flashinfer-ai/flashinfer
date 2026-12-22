"""PRQ2 plan checks for K64 tails."""

import pytest

from .test_prq2_hybrid import _plan


def test_hidden_tail_fails_at_plan_time():
    with pytest.raises(ValueError, match="divisible by 128"):
        _plan(0, geometry=(4, 192, 256), nonlinearity="silu", group=64)


def test_intermediate_tail_requires_complete_groups():
    geometry = (128, 2816, 704)
    with pytest.raises(ValueError, match="divisible"):
        _plan(0, geometry=geometry, nonlinearity="gelu_tanh", group=128)
    plan = _plan(0, geometry=geometry, nonlinearity="gelu_tanh", group=64)
    assert plan._impl.w4a16_scale_format == "prq2_r64"
