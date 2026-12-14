"""The TGV GEMM JIT spec keeps its common nvcc flags for both arch variants."""

from pathlib import Path

import pytest
import torch

from flashinfer.jit import core
from flashinfer.jit import env as jit_env
from flashinfer.jit.core import sm100a_nvcc_flags, sm100f_nvcc_flags
from flashinfer.jit.gemm.core import gen_tgv_gemm_sm10x_module


@pytest.fixture
def generated_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "check_cuda_arch", lambda: None)
    monkeypatch.setattr(jit_env, "FLASHINFER_GEN_SRC_DIR", tmp_path)
    monkeypatch.setattr(
        jit_env, "FLASHINFER_CSRC_DIR", Path(__file__).resolve().parents[3] / "csrc"
    )
    return tmp_path


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_sm_100f", [False, True])
def test_tgv_gemm_spec_enables_gdc_for_every_arch_variant(
    generated_sources, dtype, use_sm_100f
):
    # The kernel waits for the producer of B with
    # cutlass::arch::wait_on_dependent_grids(), which is a no-op unless
    # CUTLASS_ENABLE_GDC_FOR_SM100 is defined. A pdl=True launch then races the
    # producer, so the define must be present for the sm_100a build too.
    flags = gen_tgv_gemm_sm10x_module(dtype, use_sm_100f=use_sm_100f).extra_cuda_cflags

    assert "-DCUTLASS_ENABLE_GDC_FOR_SM100=1" in flags
    assert "--expt-relaxed-constexpr" in flags
    arch_flags = sm100f_nvcc_flags if use_sm_100f else sm100a_nvcc_flags
    other_flags = sm100a_nvcc_flags if use_sm_100f else sm100f_nvcc_flags
    assert arch_flags[0] in flags
    assert other_flags[0] not in flags
