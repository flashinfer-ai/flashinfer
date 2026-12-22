"""CPU regressions for b12x and CuTe-DSL FP4/MXFP8 autotuner cache key extras."""

import pytest
import torch

import flashinfer.gemm.gemm_base as gemm_base
from flashinfer.autotuner import AutoTuner, TuningConfig
from flashinfer.gemm.gemm_mm_mxfp8_cute_dsl import _b12x_gemm_mxfp8_runner
from flashinfer.utils import sm_budget


def _fp4_inputs(
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    block_size: int = 16,
    use_nvfp4: bool = True,
    with_alpha: bool = True,
):
    m, n, k = 128, 256, 512
    a = torch.empty((m, k // 2), device="meta", dtype=torch.uint8)
    b = torch.empty((k // 2, n), device="meta", dtype=torch.uint8)
    a_sf = torch.empty((m, k // block_size), device="meta", dtype=torch.uint8)
    b_sf = torch.empty((k // block_size, n), device="meta", dtype=torch.uint8)
    alpha = (
        torch.empty((1,), device="meta", dtype=torch.float32) if with_alpha else None
    )
    out = torch.empty((m, n), device="meta", dtype=out_dtype)
    return [a, b, a_sf, b_sf, alpha, out_dtype, out, block_size, use_nvfp4, None]


def _mxfp8_inputs(out_dtype: torch.dtype = torch.bfloat16):
    m, n, k = 128, 256, 512
    a = torch.empty((m, k), device="meta", dtype=torch.float8_e4m3fn)
    b = torch.empty((k, n), device="meta", dtype=torch.float8_e4m3fn)
    a_sf = torch.empty((m * k // 32,), device="meta", dtype=torch.uint8)
    b_sf = torch.empty((k * n // 32,), device="meta", dtype=torch.uint8)
    out = torch.empty((m, n), device="meta", dtype=out_dtype)
    return [a, b, a_sf, b_sf, out_dtype, out, None]


@pytest.mark.parametrize(
    "factory,sm",
    [
        (gemm_base._b12x_gemm_fp4_runner, (12, 0)),
        (gemm_base._cute_dsl_gemm_fp4_runner, (10, 0)),
    ],
)
def test_fp4_runner_cache_key_extras_distinguish_config(factory, sm):
    pytest.importorskip("cutlass")
    sm_major, sm_minor = sm

    base_runner = factory(sm_major, sm_minor, True, torch.bfloat16, True)
    base_inputs = _fp4_inputs(
        torch.bfloat16, block_size=16, use_nvfp4=True, with_alpha=True
    )
    base_key = AutoTuner._get_cache_key(
        "fp4_gemm",
        base_runner,
        tuple(AutoTuner()._get_input_sizes(base_inputs)),
        TuningConfig(),
        base_runner.get_cache_key_extras(base_inputs),
    )

    variants = [
        (
            factory(sm_major, sm_minor, True, torch.float16, True),
            _fp4_inputs(torch.float16, block_size=16, use_nvfp4=True, with_alpha=True),
        ),
        (
            factory(sm_major, sm_minor, False, torch.bfloat16, True),
            _fp4_inputs(torch.bfloat16, block_size=16, use_nvfp4=True, with_alpha=True),
        ),
        (
            factory(sm_major, sm_minor, True, torch.bfloat16, False),
            _fp4_inputs(
                torch.bfloat16, block_size=32, use_nvfp4=False, with_alpha=True
            ),
        ),
        (
            factory(sm_major, sm_minor, True, torch.bfloat16, True),
            _fp4_inputs(
                torch.bfloat16, block_size=16, use_nvfp4=True, with_alpha=False
            ),
        ),
    ]

    for runner, inputs in variants:
        assert runner.get_cache_key_extras(inputs) != base_runner.get_cache_key_extras(
            base_inputs
        )
        other_key = AutoTuner._get_cache_key(
            "fp4_gemm",
            runner,
            tuple(AutoTuner()._get_input_sizes(inputs)),
            TuningConfig(),
            runner.get_cache_key_extras(inputs),
        )
        assert other_key != base_key

    with sm_budget(8):
        budgeted_extras = base_runner.get_cache_key_extras(base_inputs)
    assert budgeted_extras != base_runner.get_cache_key_extras(base_inputs)


def test_b12x_mxfp8_runner_cache_key_extras_distinguish_dtype_and_pdl():
    pytest.importorskip("cutlass")

    bf16_pdl = _b12x_gemm_mxfp8_runner(12, 0, True, torch.bfloat16)
    fp16_pdl = _b12x_gemm_mxfp8_runner(12, 0, True, torch.float16)
    bf16_no_pdl = _b12x_gemm_mxfp8_runner(12, 0, False, torch.bfloat16)

    bf16_inputs = _mxfp8_inputs(torch.bfloat16)
    fp16_inputs = _mxfp8_inputs(torch.float16)

    assert bf16_pdl.get_cache_key_extras(bf16_inputs) == (str(torch.bfloat16), True)
    assert fp16_pdl.get_cache_key_extras(fp16_inputs) == (str(torch.float16), True)
    assert bf16_no_pdl.get_cache_key_extras(bf16_inputs) == (str(torch.bfloat16), False)
    with sm_budget(8):
        assert bf16_pdl.get_cache_key_extras(bf16_inputs) != (str(torch.bfloat16), True)

    tuner = AutoTuner()
    bf16_key = AutoTuner._get_cache_key(
        "mxfp8_gemm",
        bf16_pdl,
        tuple(tuner._get_input_sizes(bf16_inputs)),
        TuningConfig(),
        bf16_pdl.get_cache_key_extras(bf16_inputs),
    )
    fp16_key = AutoTuner._get_cache_key(
        "mxfp8_gemm",
        fp16_pdl,
        tuple(tuner._get_input_sizes(fp16_inputs)),
        TuningConfig(),
        fp16_pdl.get_cache_key_extras(fp16_inputs),
    )
    no_pdl_key = AutoTuner._get_cache_key(
        "mxfp8_gemm",
        bf16_no_pdl,
        tuple(tuner._get_input_sizes(bf16_inputs)),
        TuningConfig(),
        bf16_no_pdl.get_cache_key_extras(bf16_inputs),
    )
    assert len({bf16_key, fp16_key, no_pdl_key}) == 3
