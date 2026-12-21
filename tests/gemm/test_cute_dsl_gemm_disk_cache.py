"""The low-latency block-scaled CuTe-DSL GEMM persists its kernels in the CuTe-DSL disk cache.

The test compiles the kernel into an empty cache, drops the in-memory kernel, and runs again: the second run must load
the artifact without compiling, and both outputs must equal, bit for bit, the output of a kernel compiled in-process with
the disk cache disabled.
"""

import pytest
import torch

pytest.importorskip("cutlass")

from flashinfer.jit import cute_dsl_core  # noqa: E402
from flashinfer.jit import env as jit_env  # noqa: E402


def _gen(shape, seed, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, generator=g, device="cuda") * scale).to(torch.bfloat16)


def test_low_latency_blockscaled_gemm_reloads_from_disk_bitwise(tmp_path, monkeypatch):
    from flashinfer import mxfp8_quantize
    from flashinfer.cute_dsl.availability import is_cute_dsl_experimental_available
    from flashinfer.gemm import gemm_base

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("the low-latency block-scaled GEMM requires SM100 or SM103")
    if not is_cute_dsl_experimental_available():
        pytest.skip("nvidia-cutlass-dsl with cutlass.experimental is not available")

    # Operands first: their quantization kernels stay in the regular JIT cache.
    m, n, k = 4, 2048, 4096
    a_mx, a_sf = mxfp8_quantize(_gen((m, k), 3), True)
    b_mx, b_sf = mxfp8_quantize(_gen((n, k), 4, 0.05), True)
    workspace = torch.empty(32 << 20, dtype=torch.uint8, device="cuda")

    def inputs():
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        return [a_mx, b_mx.t(), a_sf, b_sf, torch.bfloat16, out, workspace]

    major, minor = torch.cuda.get_device_capability()
    runner = gemm_base._cutedsl_low_latency_blockscaled_gemm_runner(
        major * 10 + minor, True
    )
    clear = gemm_base._CUTEDSL_LOW_LATENCY_BLOCK_SCALED_KERNEL_CACHE.clear
    tactic = runner.get_valid_tactics(inputs(), None)[0]
    monkeypatch.setattr(jit_env, "FLASHINFER_JIT_DIR", tmp_path / "cached_ops")

    def artifacts():
        return sorted(tmp_path.rglob("*_cute_dsl/*.o"))

    def fresh(disable_cache=False):
        clear()
        if disable_cache:
            monkeypatch.setenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", "1")
        else:
            monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
        x = inputs()
        runner.forward(x, tactic=tactic)
        torch.cuda.synchronize()
        return x[5].view(torch.uint8).clone()

    try:
        in_process = fresh(disable_cache=True)
        assert not artifacts()
        built = fresh()
        persisted = artifacts()
        assert persisted, "the kernel was not persisted"
        with monkeypatch.context() as patch:
            patch.setattr(
                cute_dsl_core.JitSpecCuteDsl,
                "build",
                lambda self: pytest.fail(f"{self.name} recompiled"),
            )
            loaded = fresh()
        assert artifacts() == persisted
    finally:
        clear()
    assert torch.equal(built, in_process)
    assert torch.equal(loaded, in_process)
