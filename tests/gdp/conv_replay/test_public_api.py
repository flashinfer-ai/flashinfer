# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""flashinfer.gdp_conv_replay_decode (and its flashinfer.* re-exports) wraps the kernel package's op, sizing helpers,
gated RMSNorm and prefix-caching materializer with the same parameters.

CPU only.
"""

import inspect

import pytest

pytest.importorskip("cutlass")

import flashinfer  # noqa: E402
from flashinfer import gdp_conv_replay_decode as api  # noqa: E402
from flashinfer.gdp_conv_replay_kernels import fp8_state, materialize, op  # noqa: E402

WRAPPED = {
    "gdp_conv_replay": op.gdp_conv_replay,
    "gdp_gated_rmsnorm": op.gdp_gated_rmsnorm,
    "hist_slots": op.hist_slots,
    "conv_state_rows": op.conv_state_rows,
    "ring_start_modulus": op.ring_start_modulus,
    "workspace_bytes": op.workspace_bytes,
    "gdp_conv_replay_materialize": materialize.gdp_conv_replay_materialize,
    "gdp_conv_replay_materialize_tables": materialize.gdp_conv_replay_materialize_tables,
    "gdp_conv_replay_materialize_scale_tables": materialize.gdp_conv_replay_materialize_scale_tables,
    "gdp_conv_replay_quantize_state": fp8_state.gdp_conv_replay_quantize_state,
    "gdp_conv_replay_dequantize_state": fp8_state.gdp_conv_replay_dequantize_state,
}


def _params(fn):
    """Names, kinds and defaults (annotations aside: the wrappers spell them with typing)."""
    return [
        (p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()
    ]


@pytest.mark.parametrize("name", sorted(WRAPPED))
def test_wrapper_parameters(name):
    assert _params(getattr(api, name)) == _params(WRAPPED[name])


@pytest.mark.parametrize("name", sorted(WRAPPED))
def test_wrapper_docstring_has_parameters(name):
    doc = getattr(api, name).__doc__
    assert "Parameters\n" in doc
    for p in inspect.signature(WRAPPED[name]).parameters:
        assert p in doc, (name, p)


def test_pdl_defaults_off():
    assert (
        inspect.signature(api.gdp_conv_replay).parameters["enable_pdl"].default is False
    )
    assert (
        inspect.signature(api.gdp_gated_rmsnorm).parameters["enable_pdl"].default
        is False
    )


def test_rounding_defaults():
    """rand_seed=None rounds to nearest; stochastic_rounding=None follows rand_seed (op and materializer)."""
    for fn in (api.gdp_conv_replay, api.gdp_conv_replay_materialize):
        params = inspect.signature(fn).parameters
        assert params["rand_seed"].default is None
        assert params["stochastic_rounding"].default is None


def test_no_old_names():
    """The review-round renames: no top-level gated_rmsnorm, and none of the old parameter names."""
    assert not hasattr(flashinfer, "gated_rmsnorm")
    assert not hasattr(api, "gated_rmsnorm")
    old = {"pdl", "seed", "g_clamp"}
    for fn in (api.gdp_conv_replay, api.gdp_conv_replay_materialize):
        assert not old & set(inspect.signature(fn).parameters)


def test_op_docstring_is_the_contract():
    assert api.gdp_conv_replay.__doc__ == op.gdp_conv_replay.__doc__


def test_exports():
    for name in (
        "gdp_conv_replay",
        "gdp_gated_rmsnorm",
        "gdp_conv_replay_materialize",
    ):
        assert getattr(flashinfer, name) is getattr(api, name)
    for name in ("HIST_LAYOUTS", "DEFAULT_HIST_LAYOUT"):
        assert getattr(api, name) is getattr(op, name)
    assert api.MaterializeTables is materialize.MaterializeTables
    assert api.MaterializeScaleTables is materialize.MaterializeScaleTables
    assert set(api.__all__) <= set(dir(api))


def test_sizing_helpers():
    assert [api.conv_state_rows(t) for t in range(1, 9)] == [4, 4, 8, 8, 8, 8, 12, 12]
    for t in range(1, 9):
        assert api.conv_state_rows(t) == op.conv_state_rows(t)
        for layout in api.HIST_LAYOUTS:
            slots = api.hist_slots(t, layout)
            assert slots == op.hist_slots(t, layout) and slots >= t
            rows = api.conv_state_rows(t)
            assert api.ring_start_modulus(slots, rows, layout) == op.ring_start_modulus(
                slots, rows, layout
            )
            assert api.ring_start_modulus(slots, rows, layout) > 0
        assert api.workspace_bytes(t, 16, 8) == op.workspace_bytes(t, 16, 8)
    with pytest.raises(ValueError):
        api.hist_slots(9)
