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
