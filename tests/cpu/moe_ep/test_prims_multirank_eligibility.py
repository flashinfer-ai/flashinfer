"""Exercise the actual multi-rank admission helper without allocating a GPU."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "moe_ep/_prims_eligibility.py"
_SPEC = importlib.util.spec_from_file_location("prims_multirank_eligibility", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


@pytest.mark.parametrize(
    "pair,capabilities,native,expected",
    [
        (("NVFP4", "NVFP4"), [(10, 7)], True, None),
        (("MXFP4", "MXFP8"), [(10, 7)], True, "NVFP4 x NVFP4 only"),
        (("MXFP4", "MXFP8"), [(10, 0), (10, 3)], True, None),
        (("MXFP8", "MXFP8"), [(10, 0), (10, 7)], True, "NVFP4 x NVFP4 only"),
    ],
)
def test_multi_rank_prims_qualification(pair, capabilities, native, expected):
    reason = _MODULE.unavailable_prims_case(
        pair, capabilities, [native] * len(capabilities)
    )
    if expected is None:
        assert reason is None
    else:
        assert expected in reason


def test_native_support_disagreement_has_one_shared_skip_reason():
    reason = _MODULE.unavailable_prims_case(
        ("NVFP4", "NVFP4"), [(10, 7), (10, 7)], [True, False]
    )
    assert "natively targets SM107" in reason
