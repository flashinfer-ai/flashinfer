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

import cutlass
import pytest
import torch

from flashinfer.gemm import grouped_gemm_nt_masked
from flashinfer.gemm.kernels.grouped_gemm_masked_blackwell import (
    Sm100BlockScaledPersistentDenseGemmKernel,
    _get_masked_gemm_pipeline_opt,
)
from flashinfer.tllm_enums import ActivationType


def _swizzle(scales: torch.Tensor) -> torch.Tensor:
    e, m, k = scales.shape
    return (
        scales.view(torch.uint8)
        .reshape(e, m // 128, 4, 32, k // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .permute(3, 4, 1, 5, 2, 0)
        .view(torch.float8_e4m3fn)
    )


def _nvfp4_operand(e: int, rows: int, k: int, device: torch.device):
    codes = torch.randint(0, 16, (e, rows, k), dtype=torch.uint8, device=device)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    sf = (torch.rand((e, rows, k // 16), device=device) * 1.5 + 0.25).to(
        torch.float8_e4m3fn
    )
    return packed.permute(1, 2, 0), _swizzle(sf)


def _unswizzle_sf(sf: torch.Tensor, l: int, rows: int, k_sf: int) -> torch.Tensor:
    phys = (
        sf.contiguous().view(torch.uint8).reshape(l, rows // 128, k_sf // 4, 32, 4, 4)
    )
    return phys.permute(0, 1, 4, 3, 2, 5).reshape(l, rows, k_sf)


def test_masked_gemm_pipeline_opt_env_and_threshold(monkeypatch):
    monkeypatch.delenv("FLASHINFER_CUTEDSL_MASKED_GEMM_PIPELINE_OPT", raising=False)
    assert _get_masked_gemm_pipeline_opt(128) is False
    assert _get_masked_gemm_pipeline_opt(255) is False
    assert _get_masked_gemm_pipeline_opt(256) is True
    assert _get_masked_gemm_pipeline_opt(512) is True

    monkeypatch.setenv("FLASHINFER_CUTEDSL_MASKED_GEMM_PIPELINE_OPT", "0")
    assert _get_masked_gemm_pipeline_opt(512) is False

    monkeypatch.setenv("FLASHINFER_CUTEDSL_MASKED_GEMM_PIPELINE_OPT", "false")
    assert _get_masked_gemm_pipeline_opt(1024) is False

    monkeypatch.setenv("FLASHINFER_CUTEDSL_MASKED_GEMM_PIPELINE_OPT", "1")
    assert _get_masked_gemm_pipeline_opt(256) is True
    assert _get_masked_gemm_pipeline_opt(128) is False


def test_bf16_compact_epilogue_unlocks_six_ab_stages():
    import cutlass.cute as cute
    import cutlass.utils as utils

    def _probe_gemm(
        enable_pipeline_opt: bool,
        *,
        c_dtype=cutlass.BFloat16,
        activation_type=None,
    ):
        gemm = Sm100BlockScaledPersistentDenseGemmKernel(
            sf_vec_size=16,
            mma_tiler_mn=(128, 128),
            cluster_shape_mn=(1, 1),
            sm_version="sm_103",
            activation_type=activation_type,
            enable_pipeline_opt=enable_pipeline_opt,
        )
        gemm.a_dtype = cutlass.Float4E2M1FN
        gemm.b_dtype = cutlass.Float4E2M1FN
        gemm.sf_dtype = cutlass.Float8E4M3FN
        gemm.c_dtype = c_dtype
        gemm.quantize_output = c_dtype == cutlass.Float4E2M1FN
        gemm.a_major_mode = cute.nvgpu.tcgen05.OperandMajorMode.K
        gemm.b_major_mode = cute.nvgpu.tcgen05.OperandMajorMode.K
        gemm.c_layout = utils.LayoutEnum.ROW_MAJOR
        result = {}

        @cute.jit
        def _setup():
            gemm._setup_attributes()
            epi_shape = cute.product_each(cute.shape(gemm.epi_tile))
            result["epi_tile"] = tuple(int(x) for x in epi_shape)
            result["num_ab_stage"] = int(gemm.num_ab_stage)
            result["num_c_stage"] = int(gemm.num_c_stage)

        cute.compile(_setup)
        return result

    base_cfg = _probe_gemm(False)
    opt_cfg = _probe_gemm(True)
    gated_bf16_cfg = _probe_gemm(
        True,
        c_dtype=cutlass.BFloat16,
        activation_type=ActivationType.Swiglu.value,
    )
    gated_nvfp4_cfg = _probe_gemm(
        True,
        c_dtype=cutlass.Float4E2M1FN,
        activation_type=ActivationType.Swiglu.value,
    )

    assert base_cfg == {"epi_tile": (128, 32), "num_ab_stage": 5, "num_c_stage": 5}
    assert opt_cfg == {"epi_tile": (128, 16), "num_ab_stage": 6, "num_c_stage": 2}
    # Gated and NVFP4-quantized epilogues must retain their 64-col paired subtile.
    assert gated_bf16_cfg["epi_tile"] == (128, 64)
    assert gated_nvfp4_cfg["epi_tile"] == (128, 64)
    assert gated_nvfp4_cfg["num_ab_stage"] == 6


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_masked_gemm_pipeline_opt_bit_exact_and_graph(monkeypatch, enable_pdl):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Requires SM100/SM103 GPU")

    torch.manual_seed(2026)
    device = torch.device("cuda")
    e, m, n, k = 4, 512, 512, 1024
    lhs = _nvfp4_operand(e, m, k, device)
    rhs = _nvfp4_operand(e, n, k, device)
    masked_m = torch.tensor([0, 17, 193, 384], dtype=torch.int32, device=device)
    alpha = torch.tensor([0.5, 1.1, 0.8, 1.3], dtype=torch.float32, device=device)

    out_ref = torch.zeros((e, m, n), dtype=torch.bfloat16, device=device).permute(
        1, 2, 0
    )
    out_opt = torch.zeros((e, m, n), dtype=torch.bfloat16, device=device).permute(
        1, 2, 0
    )

    monkeypatch.setenv("FLASHINFER_CUTEDSL_MASKED_GEMM_PIPELINE_OPT", "0")
    grouped_gemm_nt_masked(
        lhs,
        rhs,
        out_ref,
        masked_m,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
        alpha=alpha,
        alpha_dtype="float32",
        enable_pdl=enable_pdl,
    )

    monkeypatch.setenv("FLASHINFER_CUTEDSL_MASKED_GEMM_PIPELINE_OPT", "1")
    graph = torch.cuda.CUDAGraph()
    grouped_gemm_nt_masked(
        lhs,
        rhs,
        out_opt,
        masked_m,
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
        alpha=alpha,
        alpha_dtype="float32",
        enable_pdl=enable_pdl,
    )
    out_opt.zero_()
    with torch.cuda.graph(graph):
        grouped_gemm_nt_masked(
            lhs,
            rhs,
            out_opt,
            masked_m,
            ab_dtype="float4_e2m1fn",
            sf_dtype="float8_e4m3fn",
            c_dtype="bfloat16",
            sf_vec_size=16,
            alpha=alpha,
            alpha_dtype="float32",
            enable_pdl=enable_pdl,
        )
    graph.replay()
    torch.cuda.synchronize()

    ref_em = out_ref.permute(2, 0, 1)
    opt_em = out_opt.permute(2, 0, 1)
    for idx, cnt in enumerate(masked_m.tolist()):
        if cnt > 0:
            assert torch.equal(opt_em[idx, :cnt], ref_em[idx, :cnt])


@pytest.mark.parametrize("enable_pdl", [False, True])
def test_masked_gemm_pipeline_opt_fused_swiglu_nvfp4_bit_exact(monkeypatch, enable_pdl):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Requires SM100/SM103 GPU")

    torch.manual_seed(2026)
    device = torch.device("cuda")
    e, m, n, k = 4, 512, 512, 1024
    n_out = n // 2
    lhs = _nvfp4_operand(e, m, k, device)
    rhs = _nvfp4_operand(e, n, k, device)
    masked_m = torch.tensor([0, 17, 193, 384], dtype=torch.int32, device=device)
    alpha = torch.tensor([0.02, 0.035, 0.025, 0.04], dtype=torch.float32, device=device)
    alpha_up = torch.tensor(
        [0.03, 0.02, 0.045, 0.03], dtype=torch.float32, device=device
    )
    token_scale = torch.rand((e, m), dtype=torch.float32, device=device) + 0.5
    out_global_scale = torch.full((e,), 100.0, dtype=torch.float32, device=device)

    out_ref = torch.zeros((e, m, n_out // 2), dtype=torch.uint8, device=device).permute(
        1, 2, 0
    )
    sf_ref = torch.zeros(
        e * m * (n_out // 16), dtype=torch.float8_e4m3fn, device=device
    )
    out_opt = torch.zeros((e, m, n_out // 2), dtype=torch.uint8, device=device).permute(
        1, 2, 0
    )
    sf_opt = torch.zeros(
        e * m * (n_out // 16), dtype=torch.float8_e4m3fn, device=device
    )

    common_kwargs = dict(
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="float4_e2m1fn",
        sf_vec_size=16,
        alpha=alpha,
        alpha_dtype="float32",
        activation_type=ActivationType.Swiglu,
        alpha_up=alpha_up,
        a_per_token_scale=token_scale,
        out_global_scale=out_global_scale,
        enable_pdl=enable_pdl,
    )

    monkeypatch.setenv("FLASHINFER_CUTEDSL_MASKED_GEMM_PIPELINE_OPT", "0")
    grouped_gemm_nt_masked(
        lhs, rhs, out_ref, masked_m, out_scale=sf_ref, **common_kwargs
    )

    monkeypatch.setenv("FLASHINFER_CUTEDSL_MASKED_GEMM_PIPELINE_OPT", "1")
    grouped_gemm_nt_masked(
        lhs, rhs, out_opt, masked_m, out_scale=sf_opt, **common_kwargs
    )
    out_opt.zero_()
    sf_opt.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grouped_gemm_nt_masked(
            lhs, rhs, out_opt, masked_m, out_scale=sf_opt, **common_kwargs
        )
    graph.replay()
    torch.cuda.synchronize()

    ref_em = out_ref.permute(2, 0, 1)
    opt_em = out_opt.permute(2, 0, 1)
    ref_sf_em = _unswizzle_sf(sf_ref, e, m, n_out // 16)
    opt_sf_em = _unswizzle_sf(sf_opt, e, m, n_out // 16)
    for idx, cnt in enumerate(masked_m.tolist()):
        if cnt > 0:
            assert torch.equal(opt_em[idx, :cnt], ref_em[idx, :cnt])
            assert torch.equal(opt_sf_em[idx, :cnt], ref_sf_em[idx, :cnt])
