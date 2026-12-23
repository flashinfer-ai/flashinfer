"""
Copyright (c) 2026 by FlashInfer team.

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

import pytest
import torch

import flashinfer.gemm.kernels.grouped_gemm_masked_blackwell as masked_blackwell
from flashinfer.gemm import grouped_gemm_nt_masked
from flashinfer.tllm_enums import ActivationType, DEFAULT_SWIGLU_LIMIT


def _swizzle(scales: torch.Tensor) -> torch.Tensor:
    e, m, k = scales.shape
    rm = (m + 127) // 128
    if m != rm * 128:
        padded = torch.zeros((e, rm * 128, k), dtype=scales.dtype, device=scales.device)
        padded[:, :m] = scales
        scales = padded
    return (
        scales.view(torch.uint8)
        .reshape(e, rm, 4, 32, k // 4, 4)
        .permute(3, 2, 1, 5, 4, 0)
        .contiguous()
        .permute(5, 2, 4, 0, 1, 3)
        .contiguous()
        .permute(3, 4, 1, 5, 2, 0)
        .view(torch.float8_e4m3fn)
    )


def _unswizzle(scales: torch.Tensor, e: int, m: int, k: int) -> torch.Tensor:
    rm = (m + 127) // 128
    if scales.dim() == 6 and tuple(scales.shape) == (32, 4, rm, 4, k // 4, e):
        phys = scales.permute(5, 2, 4, 0, 1, 3).contiguous()
    else:
        phys = scales.reshape(e, rm, k // 4, 32, 4, 4)
    return (
        phys.view(torch.uint8)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(e, rm * 128, k)[:, :m, :]
        .contiguous()
    )


def _require_blackwell() -> None:
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("Requires SM100/SM103")


def _make_inputs(m: int = 256, n: int = 512, k: int = 256, e: int = 3):
    torch.manual_seed(73)
    a = torch.randint(256, (e, m, k // 2), dtype=torch.uint8, device="cuda")
    b = torch.randint(256, (e, n, k // 2), dtype=torch.uint8, device="cuda")
    sa = (torch.rand(e, m, k // 16, device="cuda") * 0.4 + 0.1).to(torch.float8_e4m3fn)
    sb = (torch.rand(e, n, k // 16, device="cuda") * 0.4 + 0.1).to(torch.float8_e4m3fn)
    masked_m = torch.tensor([0, 1, min(m - 1, 255)], device="cuda", dtype=torch.int32)
    alpha = torch.tensor([0.4, 1.3, 0.8], device="cuda", dtype=torch.float32)
    alpha_up = torch.tensor([1.1, 0.7, 1.4], device="cuda", dtype=torch.float32)
    return a, b, sa, sb, masked_m, alpha, alpha_up


@pytest.mark.parametrize("m", [192, 256])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("per_token", [False, True])
def test_linear_sfa_matches_swizzled_bf16(m: int, gated: bool, per_token: bool):
    _require_blackwell()
    if per_token and not gated:
        pytest.skip("a_per_token_scale requires gated activation")
    e, n, k = 3, 512, 256
    a, b, sa, sb, masked_m, alpha, alpha_up = _make_inputs(m=m, n=n, k=k, e=e)
    n_out = n // 2 if gated else n
    ref_out = torch.empty(e, m, n_out, device="cuda", dtype=torch.bfloat16)
    lin_out = torch.empty_like(ref_out)
    token = (
        torch.rand(e, m, device="cuda", dtype=torch.float32) * 1.5 + 0.01
        if per_token
        else None
    )
    common = dict(
        rhs=(b.permute(1, 2, 0), _swizzle(sb)),
        masked_m=masked_m,
        alpha=alpha,
        alpha_dtype="float32",
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
    )
    if gated:
        # Exercise 4-byte aligned slice for alpha_up as well.
        alpha_up_buf = torch.cat(
            [torch.zeros(1, device="cuda", dtype=torch.float32), alpha_up]
        )
        common.update(
            activation_type=ActivationType.Swiglu,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
            alpha_up=alpha_up_buf[1:],
            a_per_token_scale=token,
        )

    grouped_gemm_nt_masked(
        lhs=(a.permute(1, 2, 0), _swizzle(sa)),
        out=ref_out.permute(1, 2, 0),
        **common,
    )
    grouped_gemm_nt_masked(
        lhs=(a.permute(1, 2, 0), sa.contiguous()),
        out=lin_out.permute(1, 2, 0),
        linear_sfa=True,
        **common,
    )
    valid = torch.arange(m, device="cuda")[None, :] < masked_m[:, None]
    torch.testing.assert_close(lin_out[valid], ref_out[valid], rtol=0, atol=0)


@pytest.mark.parametrize("m", [192, 256])
@pytest.mark.parametrize("per_token", [False, True])
def test_linear_sfa_nvfp4_output_cuda_graph(m: int, per_token: bool):
    _require_blackwell()
    e, n, k = 3, 512, 512
    a, b, sa, sb, masked_m, alpha, alpha_up = _make_inputs(m=m, n=n, k=k, e=e)
    token = (
        torch.rand(e, m, device="cuda", dtype=torch.float32) + 0.01
        if per_token
        else None
    )
    scale = torch.tensor([0.5, 2.0, 10.0], device="cuda", dtype=torch.float32)
    rm = (m + 127) // 128

    ref_out = torch.empty(e, m, n // 4, device="cuda", dtype=torch.uint8)
    lin_out = torch.empty_like(ref_out)
    ref_sf_buf = torch.empty(
        (e, rm, 4, 32, 4, 4), device="cuda", dtype=torch.float8_e4m3fn
    )
    lin_sf_buf = torch.empty_like(ref_sf_buf)
    ref_sf = ref_sf_buf.permute(3, 4, 1, 5, 2, 0)
    lin_sf = lin_sf_buf.permute(3, 4, 1, 5, 2, 0)

    common = dict(
        rhs=(b.permute(1, 2, 0), _swizzle(sb)),
        masked_m=masked_m,
        alpha=alpha,
        alpha_dtype="float32",
        alpha_up=alpha_up,
        a_per_token_scale=token,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="float4_e2m1fn",
        sf_vec_size=16,
        activation_type=ActivationType.Swiglu,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        swiglu_limit=DEFAULT_SWIGLU_LIMIT,
        out_global_scale=scale,
    )

    def run():
        ref_out.fill_(99)
        lin_out.fill_(99)
        ref_sf_buf.view(torch.uint8).fill_(127)
        lin_sf_buf.view(torch.uint8).fill_(127)
        grouped_gemm_nt_masked(
            lhs=(a.permute(1, 2, 0), _swizzle(sa)),
            out=ref_out.permute(1, 2, 0),
            out_scale=ref_sf,
            **common,
        )
        grouped_gemm_nt_masked(
            lhs=(a.permute(1, 2, 0), sa.contiguous()),
            out=lin_out.permute(1, 2, 0),
            out_scale=lin_sf,
            linear_sfa=True,
            **common,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    for counts in ([0, 1, m - 1], [m, 128, 0], [129, m, 2], [0, 0, 0]):
        masked_m.copy_(torch.tensor(counts, device="cuda", dtype=torch.int32))
        alpha.mul_(1.1)
        alpha_up.mul_(0.9)
        scale.mul_(0.75)
        if token is not None:
            token.mul_(1.05)
        graph.replay()
        valid = torch.arange(m, device="cuda")[None, :] < masked_m[:, None]
        torch.testing.assert_close(lin_out[valid], ref_out[valid], rtol=0, atol=0)
        torch.testing.assert_close(
            _unswizzle(lin_sf, e, m, 16)[valid],
            _unswizzle(ref_sf, e, m, 16)[valid],
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize(
    "case,expected_exc",
    [
        ("bad_shape", ValueError),
        ("non_contiguous", ValueError),
        ("bad_k", ValueError),
        ("bad_tiler", ValueError),
        ("bad_cluster", ValueError),
        ("swap_ab", NotImplementedError),
    ],
)
def test_linear_sfa_rejects_invalid_contract(case: str, expected_exc):
    _require_blackwell()
    k = 128 if case == "bad_k" else 256
    a, b, sa, sb, masked_m, alpha, _ = _make_inputs(m=256, n=512, k=k, e=3)
    sfa = sa.contiguous()
    kwargs = dict(
        lhs=(a.permute(1, 2, 0), sfa),
        rhs=(b.permute(1, 2, 0), _swizzle(sb)),
        out=torch.empty(3, 256, 512, device="cuda", dtype=torch.bfloat16).permute(
            1, 2, 0
        ),
        masked_m=masked_m,
        alpha=alpha,
        alpha_dtype="float32",
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
        linear_sfa=True,
    )
    if case == "bad_shape":
        kwargs["lhs"] = (a.permute(1, 2, 0), sfa[:1].flatten())
    elif case == "non_contiguous":
        kwargs["lhs"] = (a.permute(1, 2, 0), sfa.transpose(0, 1))
    elif case == "bad_tiler":
        kwargs["mma_tiler_mn"] = (256, 128)
    elif case == "bad_cluster":
        kwargs["cluster_shape_mn"] = (2, 1)
    elif case == "swap_ab":
        kwargs["is_swap_ab"] = True
    with pytest.raises(expected_exc):
        grouped_gemm_nt_masked(**kwargs)


def test_max_active_clusters_clamped_by_cluster_size(monkeypatch):
    import cutlass

    monkeypatch.setattr(masked_blackwell, "get_max_active_clusters", lambda _sz: 1000)
    op = masked_blackwell.MaskedBatchedMatmulCuteDSL(
        m=256,
        n=256,
        k=256,
        l=2,
        a_major="k",
        b_major="k",
        c_major="n",
        ab_dtype=cutlass.Float4E2M1FN,
        sf_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        alpha_dtype=cutlass.Float32,
        sf_vec_size=16,
        mma_tiler_mn=(256, 128),
        cluster_shape_mn=(2, 1),
        sm_count=16,
        sm_version="sm_100",
    )
    assert op._max_active_clusters == 8
