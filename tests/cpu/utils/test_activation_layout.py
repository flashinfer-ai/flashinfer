"""CPU-only unit tests for act_and_mul layout helpers and overlap handling."""

from types import SimpleNamespace

import pytest
import torch

import flashinfer.activation as act_mod
from flashinfer.activation import (
    _OVERLAP_ERROR_SUBSTR,
    _check_act_and_mul_input,
    _check_shape,
    _has_foldable_rows,
    _prepare_act_and_mul_input,
)


def test_has_foldable_rows_and_prepare_zero_copy():
    base = torch.randn(8, 160, dtype=torch.bfloat16)

    # Zero-copy foldable views must preserve data_ptr().
    zero_copy_views = [
        torch.randn(128, dtype=torch.bfloat16),  # 1D
        base[:, :128],  # column-strided
        base[::2, :],  # row-strided
        base[1:, 1:129],  # unaligned offset + column-strided
        torch.randn(4, 2, 160, dtype=torch.bfloat16)[:, :1, :128],  # 3D singleton dim
        torch.randn(2, 1, 3, 128, dtype=torch.bfloat16),  # 4D with inner singleton
        torch.randn(1, 128, dtype=torch.bfloat16).expand(5, 128),  # broadcast rows
    ]
    for view in zero_copy_views:
        assert _has_foldable_rows(view, min_row_stride=0)
        prepared = _prepare_act_and_mul_input(view)
        assert prepared.data_ptr() == view.data_ptr()
        assert prepared.stride() == view.stride()

    # Non-foldable views must materialize contiguous copies for input.
    non_foldable_views = [
        base[:, ::2],  # non-unit innermost stride
        torch.randn(2, 3, 128, dtype=torch.bfloat16).transpose(0, 1),
        torch.randn(1, 2, 128, dtype=torch.bfloat16).expand(3, 2, 128),
    ]
    for view in non_foldable_views:
        assert not _has_foldable_rows(view, min_row_stride=0)
        prepared = _prepare_act_and_mul_input(view)
        assert prepared.is_contiguous()
        assert prepared.data_ptr() != view.data_ptr()
        torch.testing.assert_close(prepared, view)


def test_check_shape_and_input_validation():
    with pytest.raises(ValueError, match="even"):
        _check_act_and_mul_input(torch.tensor(1.0, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="even"):
        _check_act_and_mul_input(torch.empty(4, 127, dtype=torch.bfloat16))

    # Shape mismatches raise ValueError (not AssertionError).
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="rank"):
        _check_shape(x, torch.empty(4, 1, 64, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="leading shapes"):
        _check_shape(x, torch.empty(3, 64, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="last dimension"):
        _check_shape(x, torch.empty(4, 32, dtype=torch.bfloat16))

    # Empty tensors pass validation.
    for empty_shape, out_shape in [
        ((0, 128), (0, 64)),
        ((4, 0), (4, 0)),
        ((0, 3, 128), (0, 3, 64)),
    ]:
        x_empty = torch.empty(empty_shape, dtype=torch.bfloat16)
        out_empty = torch.empty(out_shape, dtype=torch.bfloat16)
        _check_act_and_mul_input(x_empty)
        _check_shape(x_empty, out_empty)
        assert _prepare_act_and_mul_input(x_empty).data_ptr() == x_empty.data_ptr()

    # d == 1 with transposed contiguous output (stride(-1) != 1 when size(-1) == 1).
    x_d1 = torch.randn(4, 2, dtype=torch.bfloat16)
    out_d1 = torch.empty(1, 4, dtype=torch.bfloat16).T
    assert out_d1.shape == (4, 1) and out_d1.stride() == (1, 4)
    _check_shape(x_d1, out_d1)

    # Strided non-overlapping output views are accepted.
    out_base = torch.empty(8, 96, dtype=torch.bfloat16)
    _check_shape(x, out_base[::2, 3:67])

    # Non-foldable or overlapping outputs are rejected.
    with pytest.raises(ValueError, match="out must have unit innermost stride"):
        _check_shape(x, torch.empty(4, 128, dtype=torch.bfloat16)[:, ::2])
    with pytest.raises(ValueError, match="out must have unit innermost stride"):
        _check_shape(
            torch.randn(3, 2, 128, dtype=torch.bfloat16),
            torch.empty(2, 3, 64, dtype=torch.bfloat16).transpose(0, 1),
        )
    with pytest.raises(ValueError, match="out must have unit innermost stride"):
        _check_shape(x, torch.empty(1, 64, dtype=torch.bfloat16).expand(4, 64))
    with pytest.raises(ValueError, match="out must have unit innermost stride"):
        overlapping_out = torch.as_strided(out_base, (4, 64), (32, 1))
        _check_shape(x, overlapping_out)


def _spans_overlap(inp: torch.Tensor, out: torch.Tensor) -> bool:
    if inp.numel() == 0 or out.numel() == 0 or inp.device != out.device:
        return False
    in_start = inp.data_ptr()
    out_start = out.data_ptr()
    in_end = (
        in_start
        + (sum((s - 1) * st for s, st in zip(inp.shape, inp.stride(), strict=True)) + 1)
        * inp.element_size()
    )
    out_end = (
        out_start
        + (sum((s - 1) * st for s, st in zip(out.shape, out.stride(), strict=True)) + 1)
        * out.element_size()
    )
    return not (in_end <= out_start or out_end <= in_start)


def test_act_and_mul_runtime_overlap_snapshot_and_compile(monkeypatch):
    seen_calls: list[tuple[int, int, bool]] = []

    def fake_ffi(out: torch.Tensor, inp: torch.Tensor, enable_pdl: bool) -> None:
        if _spans_overlap(inp, out):
            raise ValueError(_OVERLAP_ERROR_SUBSTR)
        seen_calls.append((inp.data_ptr(), out.data_ptr(), inp.is_contiguous()))
        d = out.shape[-1]
        out.copy_(
            (torch.nn.functional.silu(inp[..., :d].float()) * inp[..., d:].float()).to(
                out.dtype
            )
        )

    fake_spec = SimpleNamespace(
        build_and_load=lambda: SimpleNamespace(silu_and_mul=fake_ffi)
    )
    act_mod.get_act_and_mul_module.cache_clear()
    monkeypatch.setattr(act_mod, "gen_act_and_mul_module", lambda name: fake_spec)
    monkeypatch.setattr(act_mod, "device_support_pdl", lambda device: False)

    try:
        # Overlapping sliding-window view retries with a contiguous snapshot.
        window_buf = torch.randn(192, dtype=torch.float16)
        window_in = window_buf.unfold(0, 128, 1)[:3]
        window_out = window_buf.view(3, 64)
        window_ref = (
            torch.nn.functional.silu(window_in[:, :64].float())
            * window_in[:, 64:].float()
        ).to(torch.float16)
        seen_calls.clear()
        act_mod.silu_and_mul(window_in, out=window_out)
        assert len(seen_calls) == 1
        assert seen_calls[0][0] != window_in.data_ptr()
        assert seen_calls[0][2]  # snapshot is contiguous
        torch.testing.assert_close(window_out, window_ref, rtol=1e-3, atol=1e-3)

        # Non-overlap ValueError from FFI must propagate without retrying.
        non_overlap_calls = 0

        def failing_ffi(out: torch.Tensor, inp: torch.Tensor, enable_pdl: bool) -> None:
            nonlocal non_overlap_calls
            non_overlap_calls += 1
            raise ValueError("other ffi failure")

        act_mod.get_act_and_mul_module.cache_clear()
        monkeypatch.setattr(
            act_mod,
            "gen_act_and_mul_module",
            lambda name: SimpleNamespace(
                build_and_load=lambda: SimpleNamespace(silu_and_mul=failing_ffi)
            ),
        )
        with pytest.raises(ValueError, match="other ffi failure"):
            act_mod.silu_and_mul(torch.randn(4, 128, dtype=torch.float32))
        assert non_overlap_calls == 1

        # Restore fake_ffi for torch.compile tests.
        act_mod.get_act_and_mul_module.cache_clear()
        monkeypatch.setattr(act_mod, "gen_act_and_mul_module", lambda name: fake_spec)

        # Under torch.compile (static and dynamic shapes), disjoint `out=` stays
        # zero-copy while aliased `out=` snapshots safely.
        for dynamic in (False, True):
            torch._dynamo.reset()

            @torch.compile(backend="eager", dynamic=dynamic)
            def compiled_disjoint(x, out):
                return act_mod.silu_and_mul(x, out=out)

            @torch.compile(backend="eager", dynamic=dynamic)
            def compiled_aliased(x):
                return act_mod.silu_and_mul(x, out=x[:, :64])

            x = torch.randn(8, 128, dtype=torch.float32)
            out = torch.empty(8, 64, dtype=torch.float32)
            ref = torch.nn.functional.silu(x[:, :64]) * x[:, 64:]

            seen_calls.clear()
            compiled_disjoint(x, out)
            assert len(seen_calls) == 1
            assert seen_calls[0][0] == x.data_ptr()
            torch.testing.assert_close(out, ref)

            x_alias = x.clone()
            seen_calls.clear()
            compiled_aliased(x_alias)
            assert len(seen_calls) == 1
            assert seen_calls[0][0] != x_alias.data_ptr()
            torch.testing.assert_close(x_alias[:, :64], ref)
    finally:
        act_mod.get_act_and_mul_module.cache_clear()
