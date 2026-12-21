# SPDX-FileCopyrightText: Copyright (c) 2026 FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the SM90 per-group BF16 to E4M3 quantizer."""

import ast
import importlib.util
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.cpu_only

_KERNEL = Path(
    "flashinfer/quantization/kernels/cute_dsl/per_token_group_quant_8bit_cute_dsl.py"
)
_ROOT = next(p for p in Path(__file__).resolve().parents if (p / _KERNEL).is_file())


def test_inline_ptx():
    tree = ast.parse((_ROOT / _KERNEL).read_text())
    ptx = {
        fn.name: ast.literal_eval(call.args[2])
        for fn in tree.body
        if isinstance(fn, ast.FunctionDef)
        for call in ast.walk(fn)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "inline_asm"
    }
    source = "\n".join(ptx.values())
    assert not re.search(r"\b(?:mul|rcp|div|max)\.[\w.]*ftz\b", source)
    assert not re.search(r"\bmax\.(?!NaN\.)", source)
    assert ptx["_absmax8"].count("max.NaN.bf16x2") == 3
    assert "max.NaN.bf16x2" in ptx["_max_bf16x2"]
    assert "max.NaN.f32" in ptx["_hmax_bf16x2"]
    assert "max.NaN.f32" in ptx["_fmax"]
    assert "div.rn.f32" in ptx["_div_rn"]

    rcp = ptx["_safe_rcp_and_flag"]
    assert "rcp.rn.f32 r, $2;" in rcp
    assert "setp.eq.f32 p_zero, $2, 0f00000000;" in rcp
    assert "setp.eq.f32 p_inf_r, r, 0f7F800000;" in rcp
    assert "setp.gt.f32 p_pos, $2, 0f00000000;" in rcp
    assert "and.pred p_sub, p_inf_r, p_pos;" in rcp
    assert "selp.f32 r, 0f00000000, r, p_zero;" in rcp
    assert "setp.eq.f32 p_inf_s, $2, 0f7F800000;" in rcp
    assert "selp.f32 r, 0f00000001, r, p_inf_s;" in rcp
    assert "selp.s32 $1, 1, 0, p_sub;" in rcp
    assert "mul.rn.f32 scaled, $1, 0f4F800000;" in ptx["_rcp_prescaled"]
    assert "rcp.rn.f32 $0, scaled;" in ptx["_rcp_prescaled"]
    for name, count in (("_quant8", 8), ("_quant8_prescaled", 16)):
        assert "0fC3E00000" not in ptx[name]
        assert ptx[name].count("mul.rn.f32") == count
        assert ptx[name].count("0f4F800000") == count - 8
        assert ptx[name].count("cvt.rn.satfinite.e4m3x2.f32") == 4


def _e4m3(x):
    """Round to nearest even on the E4M3 grid, saturating at code 0x7e."""
    mag = np.fmin(np.abs(x), 448.0)
    # The spacing below the first normal is fixed at 2^-9.
    exponent = np.frexp(np.maximum(mag, 2.0**-6))[1] - 1
    units = np.rint(np.ldexp(mag, 3 - exponent))
    code = ((exponent + 6) * 8 + units).astype(np.uint8)
    code = np.where(np.isnan(x), 0x7F, code)
    return code | (np.signbit(x).astype(np.uint8) << 7)


def _assert_e4m3_equal(actual, expected):
    # Only the NaN sign is unspecified. Keep signed zeros and saturation exact.
    expected = np.asarray(expected, dtype=np.uint8)
    nan = (expected & 0x7F) == 0x7F
    np.testing.assert_array_equal(actual[nan] & 0x7F, 0x7F)
    np.testing.assert_array_equal(actual[~nan], expected[~nan])


def _scale(groups, lanes, eps):
    # Each vector contains four packed BF16 pairs. Butterfly partners
    # stay within the group even when a warp contains multiple groups.
    vectors = groups.reshape(len(groups), -1, lanes, 4, 2)
    packed = np.abs(vectors).max(axis=(1, 3))
    offset = 1
    while offset < lanes:
        packed = np.maximum(packed, packed[:, np.arange(lanes) ^ offset])
        offset *= 2
    amax = packed[:, 0].max(axis=1)
    # PTX max orders +0 above -0, including when eps is -0.
    return np.maximum(np.float32(eps) + np.float32(0), amax) / np.float32(448)


def _quantize(x, scale):
    # Each operation rounds separately to FP32, including overflowing rcp.
    inv = np.reciprocal(scale)
    flag = np.isposinf(inv) & (scale > 0)
    inv[scale == 0] = 0
    inv[np.isposinf(scale)] = np.float32(2.0**-149)
    scaled = x.copy()
    scaled[flag] *= np.float32(2.0**32)
    inv[flag] = np.reciprocal(scale[flag] * np.float32(2.0**32))
    return _e4m3(scaled * inv), flag


@pytest.mark.parametrize("lanes", [8, 16])
@pytest.mark.parametrize("eps", [0.0, -0.0, 1e-40, 1e-10, math.nan, math.inf, -1.0])
def test_all_bf16_encodings(lanes, eps):
    bits: np.ndarray = np.arange(65536, dtype=np.uint32)
    x = (bits << 16).view(np.float32)
    groups: np.ndarray = np.zeros((len(x), 128), dtype=np.float32)
    groups[bits, bits % 128] = x

    with np.errstate(all="ignore"):
        scale = _scale(groups, lanes, eps)
        q, flag = _quantize(x, scale)
        zeros, _ = _quantize(np.zeros_like(x), scale)

        # Independent FP64 division, with a single rounding for the scale.
        amax = np.abs(x.astype(np.float64))
        floor = float(np.float32(eps))
        expected_s = (np.where(amax >= floor, amax, floor) / 448).astype(np.float32)
        nan = np.isnan(x) | math.isnan(eps)
        numeric = ~nan
        np.testing.assert_array_equal(np.isnan(scale), nan)
        np.testing.assert_array_equal(
            scale[numeric].view(np.uint32), expected_s[numeric].view(np.uint32)
        )
        np.testing.assert_array_equal(flag, (scale > 0) & (scale <= 2.0**-128))
        if eps == 0:
            np.testing.assert_array_equal(
                flag, ((bits & 0x7FFF) > 0) & ((bits & 0x7FFF) <= 0x03E0)
            )

        ratio = x.astype(np.float64) / expected_s
        ratio[expected_s == 0] = x[expected_s == 0]
        ratio[np.isinf(x)] = x[np.isinf(x)]
        ratio[nan] = np.nan
        _assert_e4m3_equal(q, _e4m3(ratio.astype(np.float32)))
        _assert_e4m3_equal(zeros, np.where(nan, 0x7F, 0))


def test_reciprocal_boundaries_and_signed_saturation():
    scale = np.array(
        [-0.0, 0.0, 2.0**-149, 2.0**-128, 0.0, math.inf, math.nan], dtype=np.float32
    )
    scale.view(np.uint32)[4] = 0x00200001  # next FP32 above 2^-128
    x = np.array(
        [-0.0, 0.0, 0.0, 224 * 2.0**-128, 0.0, -math.inf, 2.0], dtype=np.float32
    )
    with np.errstate(all="ignore"):
        q, flag = _quantize(x, scale)
    np.testing.assert_array_equal(flag, [0, 0, 1, 1, 0, 0, 0])
    _assert_e4m3_equal(q, [0x80, 0, 0, 0x76, 0, 0xFE, 0x7F])
    half = 2.0**-10
    assert float.fromhex("0x1.fep127") * 2.0**-149 < half
    np.testing.assert_array_equal(
        _e4m3(np.array([half, -half, 3 * half, math.inf])), [0, 0x80, 2, 0x7E]
    )


def test_import_does_not_initialize_cuda():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("requires torch")
    script = """
import importlib.util
import torch
from flashinfer.quantization.kernels import cute_dsl

if importlib.util.find_spec("cutlass") is not None:
    from flashinfer.quantization.kernels.cute_dsl import per_token_group_quant_8bit_cute_dsl
assert torch.cuda.is_initialized() is False
"""
    subprocess.run([sys.executable, "-c", script], cwd=_ROOT, check=True, timeout=120)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "--confcutdir", str(Path(__file__).parent)]))
