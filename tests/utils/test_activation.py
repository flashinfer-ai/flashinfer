"""
Copyright (c) 2024 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from types import SimpleNamespace

import pytest
import torch

import flashinfer
from flashinfer.utils import get_compute_capability, has_flashinfer_jit_cache
from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)


@pytest.fixture(
    autouse=not has_flashinfer_jit_cache(),
    scope="module",
)
def warmup_jit():
    flashinfer.jit.build_jit_specs(
        [
            flashinfer.activation.gen_act_and_mul_module("silu"),
            flashinfer.activation.gen_act_and_mul_module("gelu"),
            flashinfer.activation.gen_act_and_mul_module("gelu_tanh"),
        ],
        verbose=False,
    )
    yield


# Only batch_size * seq_len reaches the kernel; against 2 * num_sms rows it picks
# the split or the one-block-per-row launch. dim picks the vector width (8, 4, 2,
# 1 for 855) and the block size.
_ACT_AND_MUL_GRID = {
    "dim": [128, 256, 512, 855, 1710, 2048, 3420, 4096, 11008, 16384],
    "batch_size": [1, 2, 4, 8, 16],
    "seq_len": [1, 2, 4, 8, 16, 32, 64, 128, 512],
    "enable_pdl": [True, False],
}


def _act_and_mul_regular(axes):
    # 128 rows at dim 1710 / 3420 take the unrolled split kernel at vector width
    # 2 / 4; pairwise misses those with PDL off.
    cases = list(pairwise_product_cases(axes))
    for case in ((1710, 1, 128, False), (3420, 1, 128, False)):
        if case not in cases:
            cases.append(case)
    return cases


@parametrize_product(_ACT_AND_MUL_GRID, regular=_act_and_mul_regular)
def test_fused_silu_mul(dim, batch_size, seq_len, enable_pdl):
    x = torch.randn(batch_size, seq_len, 2 * dim).to(0).to(torch.float16)
    major, _ = get_compute_capability(x.device)
    if major < 9 and enable_pdl:
        pytest.skip("PDL is only available for Hopper and later GPUs")
    y_ref = x[..., dim:] * torch.nn.functional.silu(x[..., :dim])
    y = flashinfer.activation.silu_and_mul(x, enable_pdl=enable_pdl)
    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


@parametrize_product(_ACT_AND_MUL_GRID, regular=_act_and_mul_regular)
def test_fused_gelu_tanh_mul(dim, batch_size, seq_len, enable_pdl):
    x = torch.randn(batch_size, seq_len, 2 * dim).to(0).to(torch.float16)
    major, _ = get_compute_capability(x.device)
    if major < 9 and enable_pdl:
        pytest.skip("PDL is only available for Hopper and later GPUs")
    y_ref = x[..., dim:] * torch.nn.functional.gelu(x[..., :dim], approximate="tanh")
    y = flashinfer.activation.gelu_tanh_and_mul(x, enable_pdl=enable_pdl)
    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


@parametrize_product(_ACT_AND_MUL_GRID, regular=_act_and_mul_regular)
def test_fused_gelu_mul(dim, batch_size, seq_len, enable_pdl):
    x = torch.randn(batch_size, seq_len, 2 * dim).to(0).to(torch.float16)
    major, _ = get_compute_capability(x.device)
    if major < 9 and enable_pdl:
        pytest.skip("PDL is only available for Hopper and later GPUs")
    y_ref = x[..., dim:] * torch.nn.functional.gelu(x[..., :dim], approximate="none")
    y = flashinfer.activation.gelu_and_mul(x, enable_pdl=enable_pdl)
    torch.testing.assert_close(y_ref, y, rtol=1e-3, atol=1e-3)


_ACT_REFS = {
    "silu": torch.nn.functional.silu,
    "gelu": lambda x: torch.nn.functional.gelu(x, approximate="none"),
    "gelu_tanh": lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
}


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [855, 1710, 3420, 4096, 14336, 28672])
def test_act_and_mul_small_batch_split(act, dtype, dim):
    # Small batches split each row across several CTAs; a row's output must not
    # depend on how many rows are launched together. Large batches use one CTA per row.
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    x = torch.randn(8 * num_sms, 2 * dim, device="cuda", dtype=dtype)
    fn = getattr(flashinfer.activation, f"{act}_and_mul")
    y = fn(x)
    y_ref = (_ACT_REFS[act](x[:, :dim].float()) * x[:, dim:].float()).to(dtype)
    tol = 1e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(y, y_ref, rtol=tol, atol=tol)
    sizes = [1, 3, num_sms - 1, num_sms, num_sms + 1, 2 * num_sms - 1, 2 * num_sms]
    for num_tokens in sizes:
        torch.testing.assert_close(fn(x[:num_tokens]), y[:num_tokens], rtol=0, atol=0)


def test_act_and_mul_cuda_graph():
    # Two split launches back to back inside a graph, the second reading the first
    # one's output. On sm90+, where enable_pdl defaults to True, a multi-CTA-per-row
    # kernel then waits on another one through PDL.
    x = torch.randn(4, 2 * 14336, device="cuda", dtype=torch.bfloat16)
    y1 = torch.full((4, 14336), float("nan"), device="cuda", dtype=torch.bfloat16)
    y2 = torch.full((4, 7168), float("nan"), device="cuda", dtype=torch.bfloat16)
    y1_ref = flashinfer.activation.silu_and_mul(x)
    y2_ref = flashinfer.activation.gelu_and_mul(y1_ref)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashinfer.activation.silu_and_mul(x, out=y1)
        flashinfer.activation.gelu_and_mul(y1, out=y2)
    graph.replay()
    torch.testing.assert_close(y1, y1_ref, rtol=0, atol=0)
    torch.testing.assert_close(y2, y2_ref, rtol=0, atol=0)


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("regime", ["small", "large"])
def test_act_and_mul_strided_views(act, dtype, regime):
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = 4 if regime == "small" else 2 * num_sms + 3
    d = 64
    fn = getattr(flashinfer.activation, f"{act}_and_mul")
    tol = 1e-2 if dtype == torch.bfloat16 else 2e-3

    def ref(x):
        return (_ACT_REFS[act](x[..., :d].float()) * x[..., d:].float()).to(dtype)

    # Column-strided input view (base[:, :2*d])
    base = torch.full((rows, 2 * d + 32), 77.0, device="cuda", dtype=dtype)
    x_col = base[:, : 2 * d]
    x_col.copy_(torch.randn(rows, 2 * d, device="cuda", dtype=dtype))
    y_col = fn(x_col)
    torch.testing.assert_close(y_col, fn(x_col.contiguous()), rtol=0, atol=0)
    torch.testing.assert_close(y_col, ref(x_col), rtol=tol, atol=tol)

    # Row-strided input view (base[::2, :])
    row_base = torch.full((2 * rows, 2 * d), 77.0, device="cuda", dtype=dtype)
    x_row = row_base[::2, :]
    x_row.copy_(torch.randn(rows, 2 * d, device="cuda", dtype=dtype))
    y_row = fn(x_row)
    torch.testing.assert_close(y_row, fn(x_row.contiguous()), rtol=0, atol=0)
    torch.testing.assert_close(y_row, ref(x_row), rtol=tol, atol=tol)

    # 3D singleton-sliced input view (shape=(rows, 1, 2*d), stride=(2*(2*d+16), 2*d+16, 1))
    base_3d = torch.full((rows, 2, 2 * d + 16), 77.0, device="cuda", dtype=dtype)
    x_3d_single = base_3d[:, :1, : 2 * d]
    x_3d_single.copy_(torch.randn(rows, 1, 2 * d, device="cuda", dtype=dtype))
    y_3d_single = fn(x_3d_single)
    torch.testing.assert_close(
        y_3d_single, fn(x_3d_single.contiguous()), rtol=0, atol=0
    )

    # Broadcast input view (stride(0) == 0)
    x_bcast = torch.randn(1, 2 * d, device="cuda", dtype=dtype).expand(rows, 2 * d)
    torch.testing.assert_close(fn(x_bcast), fn(x_bcast.contiguous()), rtol=0, atol=0)

    # Non-foldable 3D transposed input and inner-strided input (contiguous fallback)
    x_trans = torch.randn(2, rows, 2 * d, device="cuda", dtype=dtype).transpose(0, 1)
    torch.testing.assert_close(fn(x_trans), fn(x_trans.contiguous()), rtol=0, atol=0)
    inner_base = torch.randn(rows, 4 * d, device="cuda", dtype=dtype)
    x_inner = inner_base[:, ::2]
    torch.testing.assert_close(fn(x_inner), fn(x_inner.contiguous()), rtol=0, atol=0)

    # Strided output view with unaligned column offset; untouched sentinel cells must survive.
    sentinel = -77.0
    out_base = torch.full((2 * rows + 1, d + 19), sentinel, device="cuda", dtype=dtype)
    out_view = out_base[1::2, 3 : 3 + d]
    ret = fn(x_col, out=out_view)
    assert ret.data_ptr() == out_view.data_ptr()
    torch.testing.assert_close(out_view, y_col, rtol=0, atol=0)
    mask = torch.ones_like(out_base, dtype=torch.bool)
    mask[1::2, 3 : 3 + d] = False
    assert torch.all(out_base[mask] == sentinel)

    # Strided unrolled split-CTA path (act_and_mul_split_strided_kernel, kUnroll=2): num_tokens in
    # [num_sms, 2 * num_sms) with d >= 2 * block_size * max_vec_size.
    if regime == "small":
        unroll_rows = max(1, 2 * num_sms - 1)
        d_u = 4096
        base_u = torch.randn(unroll_rows, 2 * d_u + 16, device="cuda", dtype=dtype)
        out_u_base = torch.full(
            (unroll_rows, d_u + 16), sentinel, device="cuda", dtype=dtype
        )
        x_u = base_u[:, : 2 * d_u]
        out_u = out_u_base[:, :d_u]
        fn(x_u, out=out_u)
        torch.testing.assert_close(out_u, fn(x_u.contiguous()), rtol=0, atol=0)
        assert torch.all(out_u_base[:, d_u:] == sentinel)


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_act_and_mul_unaligned_offset_views(act, dtype):
    fn = getattr(flashinfer.activation, f"{act}_and_mul")
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count

    # Issue repro: base[1:, 1:1+2*d] with b=31, d=256 (odd element offset + strided rows)
    b, d = 31, 256
    base = torch.randn(b + 1, 2 * d + 5, device="cuda", dtype=dtype)
    x_repro = base[1:, 1 : 1 + 2 * d]
    y_repro = fn(x_repro)
    torch.testing.assert_close(y_repro, fn(x_repro.contiguous()), rtol=0, atol=0)

    # Flat buffer offsets hitting 2B, 4B, 8B, and 16B alignments across vector widths
    # and both split-CTA (small batch) and one-CTA-per-row (large batch) kernels.
    # Use 8-element-aligned row strides with independent input/output offsets so
    # vec_size=2 and vec_size=4 pointer-alignment dispatch are genuinely exercised,
    # alongside an odd row stride that exercises vec_size=1.
    for rows in (5, 2 * num_sms + 2):
        for hidden in (64, 855, 3420, 4096):
            for pad_in, pad_out, offset_pairs in (
                (
                    8,
                    8,
                    (
                        (0, 1),
                        (1, 0),
                        (0, 2),
                        (2, 0),
                        (0, 4),
                        (4, 0),
                        (2, 4),
                        (4, 2),
                    ),
                ),
                (3, 5, ((1, 1), (2, 4), (5, 7))),
            ):
                in_stride = 2 * hidden + pad_in
                out_stride = hidden + pad_out
                raw_in = torch.randn(rows * in_stride + 16, device="cuda", dtype=dtype)
                raw_out = torch.full(
                    (rows * out_stride + 16,), -33.0, device="cuda", dtype=dtype
                )
                for in_off, out_off in offset_pairs:
                    x_view = raw_in[in_off : in_off + rows * in_stride].as_strided(
                        (rows, 2 * hidden), (in_stride, 1)
                    )
                    out_view = raw_out[
                        out_off : out_off + rows * out_stride
                    ].as_strided((rows, hidden), (out_stride, 1))
                    expected = fn(x_view.contiguous())
                    fn(x_view, out=out_view)
                    torch.testing.assert_close(out_view, expected, rtol=0, atol=0)
    torch.cuda.synchronize()


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_act_and_mul_edge_shapes(act, dtype):
    fn = getattr(flashinfer.activation, f"{act}_and_mul")
    tol = 1e-2 if dtype == torch.bfloat16 else 2e-3

    # 1D input
    x_1d = torch.randn(2 * 128, device="cuda", dtype=dtype)
    y_1d = fn(x_1d)
    y_1d_ref = (_ACT_REFS[act](x_1d[:128].float()) * x_1d[128:].float()).to(dtype)
    torch.testing.assert_close(y_1d, y_1d_ref, rtol=tol, atol=tol)

    # d == 1 with contiguous transposed out (shape=(4, 1), stride=(1, 4))
    x_d1 = torch.randn(4, 2, device="cuda", dtype=dtype)
    out_d1 = torch.empty(1, 4, device="cuda", dtype=dtype).T
    fn(x_d1, out=out_d1)
    y_d1_ref = (_ACT_REFS[act](x_d1[:, :1].float()) * x_d1[:, 1:].float()).to(dtype)
    torch.testing.assert_close(out_d1, y_d1_ref, rtol=tol, atol=tol)

    # Empty tensors (0 rows or d == 0) must return cleanly without invalid launch.
    for in_shape, out_shape in [
        ((0, 256), (0, 128)),
        ((4, 0), (4, 0)),
        ((0, 3, 256), (0, 3, 128)),
    ]:
        x_empty = torch.empty(in_shape, device="cuda", dtype=dtype)
        y_empty = fn(x_empty)
        assert y_empty.shape == out_shape
        assert y_empty.dtype == dtype
        out_empty = torch.empty(out_shape, device="cuda", dtype=dtype)
        assert fn(x_empty, out=out_empty).shape == out_shape
    torch.cuda.synchronize()


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_act_and_mul_aliasing_and_overlap(act, dtype):
    fn = getattr(flashinfer.activation, f"{act}_and_mul")

    # Overlapping input/output views from the same backing buffer execute safely via snapshot.
    overlap_buf = torch.randn(8, 128, device="cuda", dtype=dtype)
    overlap_ref = fn(overlap_buf[::2].clone())
    fn(overlap_buf[::2], out=overlap_buf[4:, :64])
    torch.testing.assert_close(overlap_buf[4:, :64], overlap_ref, rtol=0, atol=0)

    window_buf = torch.randn(192, device="cuda", dtype=dtype)
    window_in = window_buf.unfold(0, 128, 1)[:3]
    window_out = window_buf.view(3, 64)
    window_ref = fn(window_in.contiguous())
    fn(window_in, out=window_out)
    torch.testing.assert_close(window_out, window_ref, rtol=0, atol=0)

    # Disjoint equal-stride column slices run zero-copy.
    shared_cols = torch.randn(8, 192, device="cuda", dtype=dtype)
    shared_cols_ref = fn(shared_cols[:, :128].clone())
    fn(shared_cols[:, :128], out=shared_cols[:, 128:])
    torch.testing.assert_close(shared_cols[:, 128:], shared_cols_ref, rtol=0, atol=0)
    torch.cuda.synchronize()


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_act_and_mul_torch_compile(act, dtype, monkeypatch):
    fn = getattr(flashinfer.activation, f"{act}_and_mul")
    fname = f"{act}_and_mul"
    orig_gen = flashinfer.activation.gen_act_and_mul_module
    raw_mod = orig_gen(act).build_and_load()
    raw_fn = getattr(raw_mod, fname)
    ffi_calls: list[tuple[int, int]] = []

    def tracked_ffi(out, inp, enable_pdl):
        ffi_calls.append((inp.data_ptr(), out.data_ptr()))
        raw_fn(out, inp, enable_pdl)

    flashinfer.activation.get_act_and_mul_module.cache_clear()
    torch._dynamo.reset()
    monkeypatch.setattr(
        flashinfer.activation,
        "gen_act_and_mul_module",
        lambda name: SimpleNamespace(
            build_and_load=lambda: SimpleNamespace(**{fname: tracked_ffi})
        ),
    )

    try:
        # Aliased input/out views under torch.compile hit overlap retry and snapshot safely.
        @torch.compile(backend="eager")
        def compiled_aliased(x):
            return fn(x, out=x[:, :64])

        comp_buf = torch.randn(8, 128, device="cuda", dtype=dtype)
        comp_ref = fn(comp_buf.clone())
        ffi_calls.clear()
        comp_out = compiled_aliased(comp_buf)
        assert len(ffi_calls) == 2
        assert ffi_calls[0][0] == comp_buf.data_ptr()
        assert ffi_calls[1][0] != comp_buf.data_ptr()
        torch.testing.assert_close(comp_out, comp_ref, rtol=0, atol=0)
        torch.testing.assert_close(comp_buf[:, :64], comp_ref, rtol=0, atol=0)

        # Disjoint preallocated `out` under torch.compile stays single-call zero-copy.
        @torch.compile(backend="eager")
        def compiled_disjoint(x, out):
            return fn(x, out=out)

        x_disjoint = torch.randn(8, 128, device="cuda", dtype=dtype)
        out_disjoint = torch.empty(8, 64, device="cuda", dtype=dtype)
        ref_disjoint = fn(x_disjoint)
        ffi_calls.clear()
        out_compiled = compiled_disjoint(x_disjoint, out_disjoint)
        assert len(ffi_calls) == 1
        assert ffi_calls[0][0] == x_disjoint.data_ptr()
        assert out_compiled.data_ptr() == out_disjoint.data_ptr()
        torch.testing.assert_close(out_disjoint, ref_disjoint, rtol=0, atol=0)
        torch.cuda.synchronize()
    finally:
        flashinfer.activation.get_act_and_mul_module.cache_clear()


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_act_and_mul_cuda_graph_strided_views(act, dtype):
    fn = getattr(flashinfer.activation, f"{act}_and_mul")

    # CUDA graph replay with changed input data on zero-copy strided/unaligned
    # views, non-foldable transposed inputs, and overlapping in-place views.
    raw_in = torch.randn(9, 520, device="cuda", dtype=dtype)
    raw_out = torch.full((9, 270), -55.0, device="cuda", dtype=dtype)
    x_g = raw_in[1::2, 1 : 1 + 512]
    y_g = raw_out[1::2, 3 : 3 + 256]
    base_t = torch.randn(2, 4, 256, device="cuda", dtype=dtype)
    x_t = base_t.transpose(0, 1)
    y_t = torch.empty(4, 2, 128, device="cuda", dtype=dtype)
    alias_buf = torch.randn(8, 128, device="cuda", dtype=dtype)
    alias_orig = alias_buf.clone()
    y_g_ref1 = fn(x_g.contiguous())
    y_t_ref1 = fn(x_t.contiguous())
    alias_ref1 = fn(alias_orig)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(x_g, out=y_g)
        fn(x_t, out=y_t)
        fn(alias_buf, out=alias_buf[:, :64])
    alias_buf.copy_(alias_orig)
    graph.replay()
    torch.testing.assert_close(y_g, y_g_ref1, rtol=0, atol=0)
    torch.testing.assert_close(y_t, y_t_ref1, rtol=0, atol=0)
    torch.testing.assert_close(alias_buf[:, :64], alias_ref1, rtol=0, atol=0)
    # Mutate all backing buffers in place and replay again to verify no stale captures.
    raw_in.normal_()
    base_t.normal_()
    alias_buf.normal_()
    y_g_ref2 = fn(x_g.contiguous())
    y_t_ref2 = fn(x_t.contiguous())
    alias_ref2 = fn(alias_buf.clone())
    graph.replay()
    torch.testing.assert_close(y_g, y_g_ref2, rtol=0, atol=0)
    torch.testing.assert_close(y_t, y_t_ref2, rtol=0, atol=0)
    torch.testing.assert_close(alias_buf[:, :64], alias_ref2, rtol=0, atol=0)
    mask_g = torch.ones_like(raw_out, dtype=torch.bool)
    mask_g[1::2, 3 : 3 + 256] = False
    assert torch.all(raw_out[mask_g] == -55.0)
    torch.cuda.synchronize()


@pytest.mark.parametrize("act", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_act_and_mul_invalid_inputs_and_ffi_validation(act, dtype):
    fn = getattr(flashinfer.activation, f"{act}_and_mul")

    # Invalid inputs, mismatched shapes, and non-foldable outputs raise ValueError.
    with pytest.raises(ValueError):
        fn(torch.randn(4, 127, device="cuda", dtype=dtype))
    with pytest.raises(ValueError):
        fn(torch.tensor(1.0, device="cuda", dtype=dtype))
    x_ok = torch.randn(4, 128, device="cuda", dtype=dtype)
    with pytest.raises(ValueError):
        fn(x_ok, out=torch.empty(4, 1, 64, device="cuda", dtype=dtype))
    with pytest.raises(ValueError):
        fn(x_ok, out=torch.empty(3, 64, device="cuda", dtype=dtype))
    with pytest.raises(ValueError):
        fn(x_ok, out=torch.empty(4, 32, device="cuda", dtype=dtype))
    with pytest.raises(ValueError):
        fn(x_ok, out=torch.empty(4, 128, device="cuda", dtype=dtype)[:, ::2])
    with pytest.raises(ValueError):
        fn(
            torch.randn(3, 2, 128, device="cuda", dtype=dtype),
            out=torch.empty(2, 3, 64, device="cuda", dtype=dtype).transpose(0, 1),
        )
    with pytest.raises(ValueError):
        fn(x_ok, out=torch.empty(1, 64, device="cuda", dtype=dtype).expand(4, 64))

    # Direct C++ FFI module rejects non-foldable, inner-strided, or overlapping views.
    raw_mod = getattr(
        flashinfer.activation.gen_act_and_mul_module(act).build_and_load(),
        f"{act}_and_mul",
    )
    out_ok = torch.empty(4, 64, device="cuda", dtype=dtype)
    with pytest.raises(ValueError):
        raw_mod(out_ok, torch.randn(4, 256, device="cuda", dtype=dtype)[:, ::2], False)
    with pytest.raises(ValueError):
        raw_mod(
            torch.empty(3, 2, 64, device="cuda", dtype=dtype),
            torch.randn(2, 3, 128, device="cuda", dtype=dtype).transpose(0, 1),
            False,
        )
    with pytest.raises(ValueError):
        raw_mod(
            torch.empty(1, 64, device="cuda", dtype=dtype).expand(4, 64), x_ok, False
        )
    overlap_buf = torch.randn(8, 128, device="cuda", dtype=dtype)
    with pytest.raises(ValueError, match="overlap"):
        raw_mod(overlap_buf[4:, :64], overlap_buf[::2], False)

    # Disjoint equal-stride column slices are accepted directly by FFI without copying.
    shared_cols = torch.randn(8, 192, device="cuda", dtype=dtype)
    shared_cols_ref = fn(shared_cols[:, :128].clone())
    raw_mod(shared_cols[:, 128:], shared_cols[:, :128], False)
    torch.testing.assert_close(shared_cols[:, 128:], shared_cols_ref, rtol=0, atol=0)
    torch.cuda.synchronize()


if __name__ == "__main__":
    test_fused_silu_mul(128, 1, 1, True)
