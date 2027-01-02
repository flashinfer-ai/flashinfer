# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SM80/SM89+ unit and regression tests for fused_rmsnorm_silu."""

import pytest
import torch
import torch.nn.functional as F

from flashinfer.jit.rmsnorm_silu import (
    _compute_default_knobs,
    _compute_default_warps_n,
    _estimate_ctas_per_row,
    _is_lut_hit,
    gen_rmsnorm_silu_module,
    select_knobs,
)


def _get_cc() -> int:
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def _ref_rmsnorm_silu(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    rms = torch.sqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + eps)
    return F.silu((x.float() / rms) * weight.float())


@pytest.mark.parametrize(
    "hidden_size",
    [48, 64, 128, 192, 256, 320, 512, 640, 1024, 1536, 2048, 3072, 4096, 5120, 8192],
)
@pytest.mark.parametrize("num_tokens", [0, 1, 7, 1560])
def test_fused_rmsnorm_silu_bf16_fallback_shapes(num_tokens, hidden_size):
    if not torch.cuda.is_available() or _get_cc() < 80:
        pytest.skip("Requires SM80+ GPU")
    import flashinfer

    torch.manual_seed(42)
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 3.0
    weight = torch.rand(hidden_size, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5

    out = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6)
    assert out.shape == (num_tokens, hidden_size)
    assert out.dtype == torch.bfloat16
    if num_tokens > 0:
        ref = _ref_rmsnorm_silu(x, weight, eps=1e-6).to(torch.bfloat16)
        mismatches = ~torch.isclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
        assert mismatches.sum().item() == 0


@pytest.mark.parametrize(
    "hidden_size",
    [48, 64, 128, 256, 512, 640, 1024, 1536, 2048, 3072, 4096, 8192],
)
@pytest.mark.parametrize("num_tokens", [0, 1, 7, 1560])
def test_fused_rmsnorm_silu_fp8_fallback_shapes(num_tokens, hidden_size):
    if not torch.cuda.is_available() or _get_cc() < 89:
        pytest.skip("Requires SM89+ GPU for FP8 output")
    import flashinfer

    torch.manual_seed(42)
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 3.0
    weight = torch.rand(hidden_size, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5
    out = torch.empty(num_tokens, hidden_size, dtype=torch.float8_e4m3fn, device="cuda")

    res = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)
    assert res.data_ptr() == out.data_ptr()
    if num_tokens > 0:
        ref_fp8 = (
            _ref_rmsnorm_silu(x, weight, eps=1e-6)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        mismatches = ~torch.isclose(
            res.float(), ref_fp8.float(), atol=0.125, rtol=0.125
        )
        assert mismatches.sum().item() == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("hidden_size", [1024, 4096])
def test_fused_rmsnorm_silu_cuda_graph_safe(dtype, hidden_size):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    cc = _get_cc()
    if cc < 80 or (dtype == torch.float8_e4m3fn and cc < 89):
        pytest.skip("Insufficient SM capability")
    import flashinfer

    torch.manual_seed(7)
    num_tokens = 256
    x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    weight = torch.ones(hidden_size, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(num_tokens, hidden_size, dtype=dtype, device="cuda")

    # Warmup before graph capture
    flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)
    torch.cuda.synchronize()
    out.zero_()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)
    g.replay()
    torch.cuda.synchronize()

    ref = _ref_rmsnorm_silu(x, weight, eps=1e-6)
    if dtype == torch.bfloat16:
        ref = ref.to(torch.bfloat16)
        assert torch.equal(out, ref) or (
            (~torch.isclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2))
            .sum()
            .item()
            == 0
        )
    else:
        ref_fp8 = ref.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        assert (
            ~torch.isclose(out.float(), ref_fp8.float(), atol=0.125, rtol=0.125)
        ).sum().item() == 0


def test_fused_rmsnorm_silu_strided_rows_and_multi_cta():
    if not torch.cuda.is_available() or _get_cc() < 89:
        pytest.skip("Requires SM89+ GPU")
    import flashinfer
    from flashinfer.norm import _get_rmsnorm_silu_sm_count

    torch.manual_seed(9)
    rows, hidden_size = 137, 1024
    # Non-contiguous dim-0 stride, contiguous last dim
    big = torch.randn(rows, hidden_size + 64, dtype=torch.bfloat16, device="cuda")
    x = big[:, :hidden_size]
    weight = torch.rand(hidden_size, dtype=torch.bfloat16, device="cuda") + 0.5
    out_big = torch.empty(rows, hidden_size + 32, dtype=torch.bfloat16, device="cuda")
    out = out_big[:, :hidden_size]

    res = flashinfer.fused_rmsnorm_silu(x, weight, eps=1e-6, out=out)
    assert res.data_ptr() == out.data_ptr()
    ref = _ref_rmsnorm_silu(x, weight, eps=1e-6).to(torch.bfloat16)
    assert (
        ~torch.isclose(res.float(), ref.float(), atol=2e-2, rtol=2e-2)
    ).sum().item() == 0

    # Unaligned pointer + odd row stride must safely fall back to aligned copies.
    x_unaligned = big[:, 1 : 1 + hidden_size]
    out_odd = torch.empty(rows, hidden_size + 1, dtype=torch.bfloat16, device="cuda")[
        :, :hidden_size
    ]
    res_u = flashinfer.fused_rmsnorm_silu(x_unaligned, weight, eps=1e-6, out=out_odd)
    ref_u = _ref_rmsnorm_silu(x_unaligned, weight, eps=1e-6).to(torch.bfloat16)
    assert (
        ~torch.isclose(res_u.float(), ref_u.float(), atol=2e-2, rtol=2e-2)
    ).sum().item() == 0
    assert (
        ~torch.isclose(out_odd.float(), ref_u.float(), atol=2e-2, rtol=2e-2)
    ).sum().item() == 0

    # Also exercise multi-CTA (CTAS_PER_ROW > 1) kernel path directly.
    sm_count = _get_rmsnorm_silu_sm_count(x.device.index)
    cpr = _estimate_ctas_per_row(2048, 4, 0, 4, warps_n=1)
    assert cpr == 2
    rows2, hidden2 = 137, 2048
    x2 = torch.randn(rows2, hidden2, dtype=torch.bfloat16, device="cuda")
    w2 = torch.rand(hidden2, dtype=torch.bfloat16, device="cuda") + 0.5
    mod = gen_rmsnorm_silu_module(
        2048, "fp8", 8, cpr, 4, 0, 2, warps_n=1
    ).build_and_load()
    ctas_per_col = min(sm_count * 2 // cpr, (rows2 + 7) // 8)
    coop_ws = ((ctas_per_col * 8 * cpr * 16 + 127) // 128) * 128
    bar_ws = ((2 * ctas_per_col * 4 + 127) // 128) * 128
    ws = torch.empty(coop_ws + bar_ws + 128, dtype=torch.uint8, device="cuda")
    out_fp8 = torch.empty(rows2, hidden2, dtype=torch.float8_e4m3fn, device="cuda")
    empty_u8 = torch.empty(0, dtype=torch.uint8, device="cuda")
    mod.rmsnorm_silu(out_fp8.view(torch.uint8), x2, w2, 1e-6, ws, empty_u8, sm_count)
    ref_fp8 = (
        _ref_rmsnorm_silu(x2, w2, eps=1e-6).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    )
    assert (
        ~torch.isclose(out_fp8.float(), ref_fp8.float(), atol=0.125, rtol=0.125)
    ).sum().item() == 0


def test_fused_rmsnorm_silu_knob_invariants():
    # 5-tuple return arity of select_knobs and _compute_default_knobs stays unchanged.
    for C in [48, 64, 128, 192, 256, 512, 1024, 2048, 4096, 8192]:
        for dtype in ["bf16", "fp8", "nvfp4"]:
            knobs = _compute_default_knobs(C, dtype)
            if C == 48 and dtype == "nvfp4":
                assert knobs is None
                continue
            assert knobs is not None and len(knobs) == 5
            wm, sc, kcfg, occ, bpl = knobs
            wn = _compute_default_warps_n(C, bpl, dtype)
            if dtype == "nvfp4":
                assert wn == 1
            else:
                assert bpl in (2, 4, 8, 16)
                assert (wm == 4 and wn == 1) or (wm == 1 and wn in (2, 4, 8))
                assert kcfg == 2
            # LUT hits remain 5-tuples with warps_n == 1.
            assert len(select_knobs(C, 24960, dtype, sm_version=100)) == 5
    assert _is_lut_hit(1024, 24960, "bf16", sm_version=100)
    assert not _is_lut_hit(1024, 24960, "bf16", sm_version=89)


@pytest.mark.parametrize("hidden_size", [32, 96, 160])
def test_fused_rmsnorm_silu_nvfp4_single_elt_wrapper(monkeypatch, hidden_size):
    """NVFP4 num_elts == 1 (bytes_per_ldg == 2) must not divide by zero."""
    if not torch.cuda.is_available() or _get_cc() < 80:
        pytest.skip("Requires SM80+ GPU")
    import flashinfer
    import flashinfer.norm as norm_mod

    captured = {}

    class _FakeMod:
        def rmsnorm_silu(
            self, out_arg, x_in, w_in, eps, workspace, scale_row_out, sm_count
        ):
            captured["out_arg"] = out_arg
            captured["scale_row_out"] = scale_row_out

    monkeypatch.setattr(norm_mod, "get_compute_capability", lambda _dev: (10, 0))
    monkeypatch.setattr(
        norm_mod, "_get_rmsnorm_silu_module", lambda *a, **kw: _FakeMod()
    )

    torch.manual_seed(11)
    rows = 2
    x = torch.randn(rows, hidden_size, dtype=torch.bfloat16, device="cuda")
    w = torch.ones(hidden_size, dtype=torch.bfloat16, device="cuda")

    # Contiguous NVFP4 output
    out = torch.empty(
        rows, hidden_size // 2, dtype=torch.float4_e2m1fn_x2, device="cuda"
    )
    res_out, res_sf = flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out)
    assert res_out is out
    assert res_sf.shape == (rows, hidden_size // 16)
    assert captured["out_arg"].data_ptr() == out.data_ptr()

    # Odd byte stride is valid for num_elts == 1 (z_row_stride_vecs = 2 * stride is even).
    out_pad = torch.empty(
        rows, hidden_size // 2 + 1, dtype=torch.float4_e2m1fn_x2, device="cuda"
    )[:, : hidden_size // 2]
    flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out_pad)
    assert captured["out_arg"].data_ptr() == out_pad.data_ptr()


def test_fused_rmsnorm_silu_nvfp4_alignment_and_padded_strides(monkeypatch):
    """Verify NVFP4 pointer and stride alignment fallback decisions for num_elts == 8."""
    if not torch.cuda.is_available() or _get_cc() < 80:
        pytest.skip("Requires SM80+ GPU")
    import flashinfer
    import flashinfer.norm as norm_mod

    captured = {}

    class _FakeMod:
        def rmsnorm_silu(
            self, out_arg, x_in, w_in, eps, workspace, scale_row_out, sm_count
        ):
            captured["out_arg"] = out_arg
            captured["scale_row_out"] = scale_row_out

    monkeypatch.setattr(norm_mod, "get_compute_capability", lambda _dev: (10, 0))
    monkeypatch.setattr(
        norm_mod, "_get_rmsnorm_silu_module", lambda *a, **kw: _FakeMod()
    )

    rows, hidden = 2, 1024
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
    w = torch.ones(hidden, dtype=torch.bfloat16, device="cuda")

    # C=1024 -> fallback selects bytes_per_ldg=16 -> num_elts=8.
    # stride=520 and stride=768 are multiples of 8 -> direct write (z_row_stride_vecs even).
    for stride in (520, 768):
        out_view = torch.empty(
            rows, stride, dtype=torch.float4_e2m1fn_x2, device="cuda"
        )[:, : hidden // 2]
        flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out_view)
        assert captured["out_arg"].data_ptr() == out_view.data_ptr()
        assert captured["out_arg"].stride(0) == stride

    # stride=516 and stride=521 are not multiples of 8 -> must use contiguous temp buffer.
    for stride in (516, 521):
        out_view = torch.empty(
            rows, stride, dtype=torch.float4_e2m1fn_x2, device="cuda"
        )[:, : hidden // 2]
        flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out_view)
        assert captured["out_arg"].is_contiguous()
        assert captured["out_arg"].stride(0) == hidden // 2

    # 4B-aligned (non-8B-aligned) NVFP4 output pointer -> must use aligned temp buffer.
    buf = torch.empty(rows * (hidden // 2) + 4, dtype=torch.uint8, device="cuda")
    out_unaligned_ptr = buf[4:].view(torch.float4_e2m1fn_x2).view(rows, hidden // 2)
    assert out_unaligned_ptr.data_ptr() % 8 == 4
    flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out_unaligned_ptr)
    assert captured["out_arg"].data_ptr() % 8 == 0


def test_fused_rmsnorm_silu_nvfp4_zero_tokens_validates_block_scale(monkeypatch):
    """Zero-token NVFP4 must still validate supplied block_scale and launch no kernel."""
    if not torch.cuda.is_available() or _get_cc() < 80:
        pytest.skip("Requires SM80+ GPU")
    import flashinfer
    import flashinfer.norm as norm_mod

    def _should_not_build(*_args, **_kwargs):
        raise AssertionError("kernel module must not be built for zero tokens")

    monkeypatch.setattr(norm_mod, "get_compute_capability", lambda _dev: (10, 0))
    monkeypatch.setattr(norm_mod, "_get_rmsnorm_silu_module", _should_not_build)

    x = torch.empty(0, 1024, dtype=torch.bfloat16, device="cuda")
    w = torch.ones(1024, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(0, 512, dtype=torch.float4_e2m1fn_x2, device="cuda")

    bad_shape = torch.empty(1, 1, dtype=torch.float8_e4m3fn, device="cuda")
    with pytest.raises(ValueError, match="block_scale shape mismatch"):
        flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out, block_scale=bad_shape)

    bad_dtype = torch.empty(0, 64, dtype=torch.float32, device="cuda")
    with pytest.raises(ValueError, match="block_scale must be float8_e4m3fn"):
        flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out, block_scale=bad_dtype)

    bad_device = torch.empty(0, 64, dtype=torch.float8_e4m3fn, device="cpu")
    with pytest.raises(ValueError, match="same device"):
        flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out, block_scale=bad_device)

    good_sf = torch.empty(0, 64, dtype=torch.float8_e4m3fn, device="cuda")
    ret_out, sf = flashinfer.fused_rmsnorm_silu(
        x, w, eps=1e-6, out=out, block_scale=good_sf
    )
    assert ret_out is out
    assert sf is good_sf


@pytest.mark.parametrize(
    "hidden_size,bytes_per_ldg",
    [(32, 2), (64, 4), (128, 8), (160, 2), (320, 4), (512, 8), (640, 8), (1024, 16)],
)
def test_fused_rmsnorm_silu_nvfp4_addressing_invariants(hidden_size, bytes_per_ldg):
    """Verify NVFP4 z/sf address formulas stay aligned, bijective, and in-bounds."""
    num_elts = bytes_per_ldg // 2
    vec_cols = hidden_size // num_elts
    vec_cols_per_ldg = 32
    assert vec_cols % vec_cols_per_ldg == 0
    ldgs = vec_cols // vec_cols_per_ldg
    rows = 2
    sf_count = 2 * num_elts
    sf_row_bytes = hidden_size // 16
    sf_total_bytes = rows * sf_row_bytes
    contiguous_stride = hidden_size // 2

    for stride in (
        contiguous_stride,
        contiguous_stride + 4,
        contiguous_stride + 8,
        768,
    ):
        if stride % num_elts != 0:
            continue
        z_row_stride_vecs = (stride // num_elts) * 2
        assert z_row_stride_vecs % 2 == 0
        for row in range(rows):
            sf_offsets = []
            for it in range(ldgs):
                # BlockScaleRowHelper stores sf_out on lane == 0.
                c = 0
                logical_vec = it * vec_cols_per_ldg + c
                sf_row_idx = (row * vec_cols + logical_vec) // 32
                sf_byte_off = sf_row_idx * sf_count
                assert sf_byte_off + sf_count <= sf_total_bytes
                assert sf_byte_off == (row * sf_row_bytes) + (
                    (logical_vec * num_elts) // 16
                )
                sf_offsets.extend(range(sf_byte_off, sf_byte_off + sf_count))
                for c_lane in range(0, vec_cols_per_ldg, 2):
                    c_vec = it * vec_cols_per_ldg + c_lane
                    z_idx = row * z_row_stride_vecs + c_vec
                    byte_off = (z_idx // 2) * num_elts
                    assert byte_off == row * stride + (c_vec // 2) * num_elts

            # Every scale byte in each row must be written exactly once.
            assert len(sf_offsets) == sf_row_bytes
            assert set(sf_offsets) == set(
                range(row * sf_row_bytes, (row + 1) * sf_row_bytes)
            )


def test_fused_rmsnorm_silu_fp8_8b_aligned_out_view():
    """8B-aligned (non-16B-aligned) FP8 output views at C=1024 must run zero-copy."""
    if not torch.cuda.is_available() or _get_cc() < 89:
        pytest.skip("Requires SM89+ GPU for FP8 output")
    import flashinfer

    torch.manual_seed(17)
    rows, hidden = 7, 1024  # fallback selects bytes_per_ldg=16, num_elts=8
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda") * 2.0
    w = torch.rand(hidden, dtype=torch.bfloat16, device="cuda") + 0.5
    ref_fp8 = (
        _ref_rmsnorm_silu(x, w, eps=1e-6).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    )

    # Contiguous FP8 view at byte offset 8 (8B-aligned, not 16B-aligned).
    raw = torch.empty(rows * hidden + 8, dtype=torch.float8_e4m3fn, device="cuda")
    out_8b = raw[8:].view(rows, hidden)
    assert out_8b.data_ptr() % 16 == 8
    res = flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out_8b)
    assert res.data_ptr() == out_8b.data_ptr()
    assert (
        ~torch.isclose(out_8b.float(), ref_fp8.float(), atol=0.125, rtol=0.125)
    ).sum().item() == 0

    # Padded 8B-stride FP8 view (stride divisible by 8, 16B-aligned ptr).
    pad_stride = hidden + 8
    raw_pad = torch.full(
        (rows, pad_stride + 32), 7.0, dtype=torch.float8_e4m3fn, device="cuda"
    )
    off = (16 - (raw_pad.data_ptr() % 16)) % 16
    flat_pad = raw_pad.view(-1)
    out_pad = flat_pad[off : off + rows * pad_stride].view(rows, pad_stride)[:, :hidden]
    assert out_pad.data_ptr() % 16 == 0
    assert out_pad.stride(0) == pad_stride
    res_pad = flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out_pad)
    assert res_pad.data_ptr() == out_pad.data_ptr()
    assert (
        ~torch.isclose(out_pad.float(), ref_fp8.float(), atol=0.125, rtol=0.125)
    ).sum().item() == 0
    pad_view = flat_pad[off : off + rows * pad_stride].view(rows, pad_stride)
    assert (pad_view[:, hidden:] == 7.0).all()

    # Padded 8B-stride FP8 view at 8B-aligned (non-16B-aligned) pointer.
    raw_pad2 = torch.full(
        (rows, pad_stride + 32), 7.0, dtype=torch.float8_e4m3fn, device="cuda"
    )
    off2 = ((16 - (raw_pad2.data_ptr() % 16)) % 16) + 8
    flat_pad2 = raw_pad2.view(-1)
    out_pad_8b = flat_pad2[off2 : off2 + rows * pad_stride].view(rows, pad_stride)[
        :, :hidden
    ]
    assert out_pad_8b.data_ptr() % 16 == 8
    assert out_pad_8b.stride(0) == pad_stride
    res_pad2 = flashinfer.fused_rmsnorm_silu(x, w, eps=1e-6, out=out_pad_8b)
    assert res_pad2.data_ptr() == out_pad_8b.data_ptr()
    assert (
        ~torch.isclose(out_pad_8b.float(), ref_fp8.float(), atol=0.125, rtol=0.125)
    ).sum().item() == 0
    pad_view2 = flat_pad2[off2 : off2 + rows * pad_stride].view(rows, pad_stride)
    assert (pad_view2[:, hidden:] == 7.0).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_fused_rmsnorm_silu_zero_and_overlapping_row_strides(dtype):
    """Zero-stride expanded inputs and overlapping input/output views must be safe."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    cc = _get_cc()
    if cc < 80 or (dtype == torch.float8_e4m3fn and cc < 89):
        pytest.skip("Insufficient SM capability")
    import flashinfer
    from flashinfer.jit.rmsnorm_silu import select_knobs

    torch.manual_seed(23)
    rows, hidden = 9, 1024
    w = torch.rand(hidden, dtype=torch.bfloat16, device="cuda") + 0.5
    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (0.125, 0.125)

    def _to_ref(x_t, w_t=w):
        ref = _ref_rmsnorm_silu(x_t, w_t, eps=1e-6)
        if dtype == torch.bfloat16:
            return ref.to(torch.bfloat16)
        return ref.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    # 1. Expanded input with stride(0) == 0.
    row = torch.randn(1, hidden, dtype=torch.bfloat16, device="cuda") * 2.0
    x_exp = row.expand(rows, hidden)
    assert x_exp.stride(0) == 0
    out_exp = torch.empty(rows, hidden, dtype=dtype, device="cuda")
    flashinfer.fused_rmsnorm_silu(x_exp, w, eps=1e-6, out=out_exp)
    ref_exp = _to_ref(x_exp)
    assert (
        ~torch.isclose(out_exp.float(), ref_exp.float(), atol=atol, rtol=rtol)
    ).sum().item() == 0

    # 2. Overlapping input with 0 < stride(0) < hidden and stride(0) % num_elts == 0.
    x_buf = torch.randn(rows + 2, hidden, dtype=torch.bfloat16, device="cuda") * 2.0
    x_ov = x_buf.as_strided((rows, hidden), (hidden // 2, 1))
    assert 0 < x_ov.stride(0) < hidden
    out_ov_in = torch.empty(rows, hidden, dtype=dtype, device="cuda")
    flashinfer.fused_rmsnorm_silu(x_ov, w, eps=1e-6, out=out_ov_in)
    ref_ov = _to_ref(x_ov)
    assert (
        ~torch.isclose(out_ov_in.float(), ref_ov.float(), atol=atol, rtol=rtol)
    ).sum().item() == 0

    # 3. Overlapping output with 0 < stride(0) < hidden and stride(0) % num_elts == 0.
    # Use a column-constant input & unit weight so overlapping rows carry identical
    # values, making the staged temp-buffer + copy_ back bit-exact regardless of
    # PyTorch's parallel row copy order.
    x_const = torch.full((1, hidden), 1.5, dtype=torch.bfloat16, device="cuda").expand(
        rows, hidden
    )
    w_ones = torch.ones(hidden, dtype=torch.bfloat16, device="cuda")
    out_const = torch.empty(rows, hidden, dtype=dtype, device="cuda")
    flashinfer.fused_rmsnorm_silu(x_const, w_ones, eps=1e-6, out=out_const)
    ref_const = _to_ref(x_const, w_ones)
    assert (
        ~torch.isclose(out_const.float(), ref_const.float(), atol=atol, rtol=rtol)
    ).sum().item() == 0
    assert torch.equal(out_const[0], out_const[-1])

    out_buf = torch.full((rows + 2, hidden), 3.5, dtype=dtype, device="cuda")
    out_ov = out_buf.as_strided((rows, hidden), (hidden // 2, 1))
    flashinfer.fused_rmsnorm_silu(x_const, w_ones, eps=1e-6, out=out_ov)
    written_elems = (rows - 1) * (hidden // 2) + hidden
    out_flat = out_buf.view(-1)
    assert torch.equal(
        out_flat[:written_elems],
        out_const[0, 0].expand(written_elems),
    )
    assert (out_flat[written_elems:] == 3.5).all()

    # 4. Direct C++ binding must also reject zero/overlapping row strides for rows > 1.
    _, _, _, _, bpl = select_knobs(
        hidden, rows, "bf16" if dtype == torch.bfloat16 else "fp8", cc
    )
    wn = _compute_default_warps_n(
        hidden, bpl, "bf16" if dtype == torch.bfloat16 else "fp8"
    )
    mod = gen_rmsnorm_silu_module(
        hidden,
        "bf16" if dtype == torch.bfloat16 else "fp8",
        4 if wn == 1 else 1,
        1,
        bpl,
        2,
        1,
        warps_n=wn,
    ).build_and_load()
    empty_u8 = torch.empty(0, dtype=torch.uint8, device="cuda")
    out_arg = out_exp.view(torch.uint8) if dtype == torch.float8_e4m3fn else out_exp
    with pytest.raises(Exception, match="row stride"):
        mod.rmsnorm_silu(out_arg, x_exp, w, 1e-6, empty_u8, empty_u8, 128)
    x_dense = x_exp.contiguous()
    with pytest.raises(Exception, match="row stride"):
        mod.rmsnorm_silu(out_ov, x_dense, w, 1e-6, empty_u8, empty_u8, 128)


@pytest.mark.parametrize(
    "hidden_size,bytes_per_ldg,pad_stride",
    [(160, 2, 88), (320, 4, 168), (512, 16, 520), (640, 8, 328), (1024, 16, 768)],
)
def test_fused_rmsnorm_silu_nvfp4_multiload_values_and_scales(
    monkeypatch, hidden_size, bytes_per_ldg, pad_stride
):
    """Multi-load NVFP4 kernels must write all block_scale bytes and exact FP4 values."""
    if not torch.cuda.is_available() or _get_cc() < 89:
        pytest.skip("Requires SM89+ GPU")
    if _get_cc() < 100 and torch.version.cuda is not None:
        cuda_major, cuda_minor = (int(p) for p in torch.version.cuda.split(".")[:2])
        if (cuda_major, cuda_minor) < (12, 8):
            pytest.skip("Requires CUDA 12.8+ for NVFP4 software conversion on SM89")
    import flashinfer
    import flashinfer.norm as norm_mod

    if _get_cc() < 100:
        monkeypatch.setattr(norm_mod, "get_compute_capability", lambda _dev: (10, 0))

    torch.manual_seed(29)
    rows = 5
    knobs = select_knobs(hidden_size, rows, "nvfp4", sm_version=100)
    assert knobs is not None and knobs[4] == bytes_per_ldg
    x = torch.randn(rows, hidden_size, dtype=torch.bfloat16, device="cuda") * 3.0 + 1.0
    w = torch.rand(hidden_size, dtype=torch.bfloat16, device="cuda") * 1.5 + 0.5
    ref_f32 = _ref_rmsnorm_silu(x, w, eps=1e-6)

    # Reference NVFP4 block scales and E2M1 nibbles.
    ref_blocks = ref_f32.view(rows, hidden_size // 16, 16)
    ref_amax = ref_blocks.abs().amax(dim=-1)
    ref_scale_f32 = (ref_amax / 6.0).clamp(min=1.1754943508222875e-38)
    ref_scale_e4m3 = ref_scale_f32.to(torch.float8_e4m3fn)
    e2m1_grid = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device="cuda"
    )
    ref_scaled = ref_blocks / ref_scale_e4m3.float().unsqueeze(-1)
    ref_abs = ref_scaled.abs().unsqueeze(-1)
    ref_idx = (ref_abs - e2m1_grid).abs().argmin(dim=-1)
    ref_nibbles = ref_idx + torch.where(ref_scaled < 0, 8, 0)
    ref_nibbles = ref_nibbles.view(rows, hidden_size)

    for stride in (hidden_size // 2, pad_stride):
        out_full = torch.empty(
            rows, stride, dtype=torch.float4_e2m1fn_x2, device="cuda"
        )
        out_view = out_full[:, : hidden_size // 2]
        # Pre-fill block_scale with non-zero sentinel (NaN) to catch unwritten bytes.
        sf = torch.full(
            (rows, hidden_size // 16),
            0x7F,
            dtype=torch.uint8,
            device="cuda",
        ).view(torch.float8_e4m3fn)

        res_out, res_sf = flashinfer.fused_rmsnorm_silu(
            x, w, eps=1e-6, out=out_view, block_scale=sf
        )
        assert res_out.data_ptr() == out_view.data_ptr()
        assert res_sf.data_ptr() == sf.data_ptr()

        # No unwritten sentinel bytes, and every block scale matches E4M3 reference.
        sf_u8 = res_sf.view(torch.uint8)
        assert not (sf_u8 == 0x7F).any(), (
            f"Unwritten sentinel scale byte for C={hidden_size}, stride={stride}"
        )
        scale_diff = (res_sf.float() - ref_scale_e4m3.float()).abs()
        assert (scale_diff <= res_sf.float() * 0.125 + 1e-3).all(), (
            f"Scale mismatch for C={hidden_size}, stride={stride}: max_diff={scale_diff.max().item()}"
        )

        # Unpack FP4 nibbles and verify <= 1 E2M1 ULP vs reference.
        z_u8 = res_out.view(torch.uint8)
        low = z_u8 & 0x0F
        high = (z_u8 >> 4) & 0x0F
        got_nibbles = torch.stack((low, high), dim=-1).view(rows, hidden_size)
        nibble_diff = (got_nibbles.int() - ref_nibbles.int()).abs()
        assert nibble_diff.max().item() <= 1, (
            f"NVFP4 nibble mismatch for C={hidden_size}, stride={stride}: "
            f"max_diff={nibble_diff.max().item()}"
        )
