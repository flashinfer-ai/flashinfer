import types

import pytest
import torch

import flashinfer
import flashinfer.cascade as cascade_mod


def _make_inputs(s_dtype=torch.float32):
    seq_len, num_heads, head_dim = 4, 4, 16
    v = torch.ones((seq_len, num_heads, head_dim), dtype=torch.float16)
    s = torch.zeros((seq_len, num_heads), dtype=s_dtype)
    v_other = torch.full((seq_len, num_heads, head_dim), 3.0, dtype=torch.float16)
    s_other = torch.full((seq_len, num_heads), 2.0, dtype=torch.float32)
    return v, s, v_other, s_other


@pytest.mark.parametrize("bad_s_dtype", [torch.float16, torch.bfloat16])
def test_merge_state_in_place_rejects_non_float32_s(monkeypatch, bad_s_dtype):
    called = []
    monkeypatch.setattr(
        cascade_mod,
        "get_cascade_module",
        lambda: types.SimpleNamespace(merge_state_in_place=lambda *a: called.append(a)),
    )
    v, s, v_other, s_other = _make_inputs(s_dtype=bad_s_dtype)
    with pytest.raises(ValueError, match="float32"):
        flashinfer.merge_state_in_place(v, s, v_other, s_other)
    assert not called


def test_merge_state_in_place_rejects_non_contiguous_mask(monkeypatch):
    called = []
    monkeypatch.setattr(
        cascade_mod,
        "get_cascade_module",
        lambda: types.SimpleNamespace(merge_state_in_place=lambda *a: called.append(a)),
    )
    v, s, v_other, s_other = _make_inputs(s_dtype=torch.float32)
    mask_table = torch.tensor(
        [[True, False], [True, False], [True, False], [True, False]],
        dtype=torch.bool,
    )
    strided_mask = mask_table[:, 0]
    assert not strided_mask.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        flashinfer.merge_state_in_place(v, s, v_other, s_other, mask=strided_mask)
    assert not called


@pytest.mark.parametrize("bad_mask_dtype", [torch.int32, torch.int64, torch.float32])
def test_merge_state_in_place_rejects_non_byte_mask_dtype(monkeypatch, bad_mask_dtype):
    called = []
    monkeypatch.setattr(
        cascade_mod,
        "get_cascade_module",
        lambda: types.SimpleNamespace(merge_state_in_place=lambda *a: called.append(a)),
    )
    v, s, v_other, s_other = _make_inputs(s_dtype=torch.float32)
    bad_mask = torch.ones((4,), dtype=bad_mask_dtype)
    with pytest.raises(ValueError, match="bool or torch.uint8"):
        flashinfer.merge_state_in_place(v, s, v_other, s_other, mask=bad_mask)
    assert not called


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.uint8])
def test_merge_state_in_place_accepts_valid_inputs(monkeypatch, mask_dtype):
    called = []
    monkeypatch.setattr(
        cascade_mod,
        "get_cascade_module",
        lambda: types.SimpleNamespace(merge_state_in_place=lambda *a: called.append(a)),
    )
    v, s, v_other, s_other = _make_inputs(s_dtype=torch.float32)
    mask = torch.ones((4,), dtype=mask_dtype)
    flashinfer.merge_state_in_place(v, s, v_other, s_other, mask=mask)
    assert len(called) == 1
    assert called[0][1].data_ptr() == s.data_ptr()
