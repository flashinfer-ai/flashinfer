"""Check the process-wide CuTe compile lock without compiling GPU kernels."""

from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from inspect import signature
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    "stage,module_name,kernel_name",
    [
        (
            "gather",
            "blockscaled_contiguous_gather_grouped_gemm_act_fusion",
            "BlockScaledContiguousGatherGroupedGemmKernel",
        ),
        (
            "finalize",
            "blockscaled_contiguous_grouped_gemm_finalize_fusion",
            "Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel",
        ),
    ],
    ids=["gather", "finalize"],
)
def test_grouped_gemm_compile_lock(monkeypatch, stage, module_name, kernel_name):
    pytest.importorskip("cutlass")
    from flashinfer.jit import cute_dsl_core

    module = import_module(f"flashinfer.fused_moe.cute_dsl.{module_name}")
    getter = getattr(module, f"_get_compiled_{stage}_kernel")
    monkeypatch.setattr(module, f"_{stage}_kernel_cache", {})
    monkeypatch.setattr(module, kernel_name, Mock())
    # The stub compiler needs no real tensor pointers, dtypes or dimensions.
    args = {
        name: None
        for name, param in signature(getter).parameters.items()
        if param.default is param.empty
    }
    args["mma_tiler_mn"] = (128, 128)
    lock = cute_dsl_core._compile_lock

    def can_compile():
        if not lock.acquire(blocking=False):
            return False
        lock.release()
        return True

    def compile_kernel(*args, **kwargs):
        # Probe from another thread because the compiler lock is reentrant.
        assert not worker.submit(can_compile).result(timeout=5)
        return object()

    compiler = Mock(side_effect=compile_kernel)
    monkeypatch.setattr(module.cute, "compile", compiler)
    with ThreadPoolExecutor(max_workers=1) as worker:
        ffi = getter(**args)
        assert compiler.call_args.kwargs["options"] == "--enable-tvm-ffi"
        if stage == "gather":
            native = getter(**args, zero_out_ptr=object())
            assert native is not ffi
            assert "options" not in compiler.call_args.kwargs
        assert worker.submit(can_compile).result(timeout=5)

    # A cache hit must neither enter the compile lock nor invoke the compiler.
    monkeypatch.setattr(cute_dsl_core, "_compile_lock", None)
    compiler.reset_mock()
    assert getter(**args) is ffi
    compiler.assert_not_called()
