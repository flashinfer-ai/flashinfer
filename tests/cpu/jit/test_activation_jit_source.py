# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for gated-activation row-stride and alignment helpers (#10092)."""

import pytest
import torch

from flashinfer.activation import (
    _check_shape,
    _has_foldable_rows,
    _prepare_act_and_mul_input,
)
from flashinfer.jit.activation import act_func_def_str, get_act_and_mul_cu_str


@pytest.mark.cpu_only
def test_act_and_mul_prepare_keeps_strided_2d_zero_copy():
    base = torch.randn(8, 160, dtype=torch.bfloat16)
    col_slice = base[:, :128]
    row_slice = base[::2, :128]
    offset_view = base[1:, 1:129]

    for view in (col_slice, row_slice, offset_view):
        assert _has_foldable_rows(view)
        prepared = _prepare_act_and_mul_input(view)
        assert prepared.data_ptr() == view.data_ptr()
        assert prepared.stride() == view.stride()

    # Last-dim strided input is materialized contiguously; strided last-dim output is rejected.
    strided_inner = base[:, ::2]
    assert not _has_foldable_rows(strided_inner)
    prepared_inner = _prepare_act_and_mul_input(strided_inner)
    assert prepared_inner.is_contiguous()

    bad_out = torch.empty((8, 128), dtype=torch.bfloat16)[:, ::2]
    with pytest.raises(ValueError, match="unit innermost stride"):
        _check_shape(base[:, :128], bad_out)


@pytest.mark.cpu_only
@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
def test_act_and_mul_cu_template_renders_stride_and_alignment_guards(act):
    cu_src = get_act_and_mul_cu_str(act, act_func_def_str[act])
    assert "in_row_stride" in cu_src
    assert "out_row_stride" in cu_src
    assert "std::gcd<uint64_t>(align_elems, in_addr / sizeof(c_type))" in cu_src
    assert 'check_dense_leading_dims(input, 1, "input")' in cu_src
