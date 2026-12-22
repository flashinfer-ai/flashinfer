"""``FLASHINFER_CUTE_MOE_MID_QUANT_SF_UNIT`` selects the unit-mode mid quantizer.

Only ``0`` (default quantizer) and ``2`` (unit mode, the ring stage count that is built and
tested) are accepted; the number is passed to the kernel as its stage count, so any other
value must be rejected. Pure host-side checks -- no GPU work.
"""

import pytest

pytest.importorskip("cutlass")

from flashinfer.fused_moe.cute_dsl.fused_moe import (  # noqa: E402
    _MID_QUANT_SF_UNIT_MIN_ROUTED_ROWS,
    _mid_quant_sf_unit,
)

_ENV = "FLASHINFER_CUTE_MOE_MID_QUANT_SF_UNIT"


def test_default_depends_on_routed_rows(monkeypatch):
    monkeypatch.delenv(_ENV, raising=False)
    assert _mid_quant_sf_unit(_MID_QUANT_SF_UNIT_MIN_ROUTED_ROWS - 1) == 0
    assert _mid_quant_sf_unit(_MID_QUANT_SF_UNIT_MIN_ROUTED_ROWS) == 2


@pytest.mark.parametrize("value,expected", [("0", 0), ("2", 2)])
def test_accepted_values_override_default(monkeypatch, value, expected):
    monkeypatch.setenv(_ENV, value)
    assert _mid_quant_sf_unit(1) == expected
    assert _mid_quant_sf_unit(10**6) == expected


@pytest.mark.parametrize("value", ["1", "3", "4", "-1", "on", ""])
def test_other_values_are_rejected(monkeypatch, value):
    monkeypatch.setenv(_ENV, value)
    with pytest.raises(ValueError, match=_ENV):
        _mid_quant_sf_unit(1)
