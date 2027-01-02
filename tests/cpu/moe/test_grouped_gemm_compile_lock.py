"""Check the process-wide CuTe compile lock without compiling GPU kernels."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib import import_module
from inspect import signature
from threading import Event, current_thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def _grouped_getter(monkeypatch, stage, module_name, kernel_name):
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
    return module, getter, args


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

    module, getter, args = _grouped_getter(monkeypatch, stage, module_name, kernel_name)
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


def _backend_call(monkeypatch, module):
    import torch

    def tensor(dtype, shape):
        t = Mock(
            dtype=dtype,
            shape=shape,
            ndim=len(shape),
            device=torch.device("cuda:0"),
            is_cuda=True,
        )
        t.data_ptr.return_value = 32
        t.numel.return_value = 128
        return t

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(module, "make_ptr", Mock())
    if module.__name__.endswith("moe_finalize"):
        monkeypatch.setattr(module, "_kernel_cache", {})
        monkeypatch.setattr(module, "_MoeFinalizeKernel", Mock())
        monkeypatch.setattr(module, "get_device_sm_count", lambda _: 128)
        x = tensor(torch.bfloat16, (128, 128))
        ids = tensor(torch.int32, (128, 1))
        scales = tensor(torch.float32, (128, 1))
        out = tensor(torch.bfloat16, (128, 128))
        return lambda: module.moe_unpermute(x, out, ids, scales, 128, 1)

    if module.__name__.endswith("moe_swap_ab"):
        fn = module._run_blockscaled_gemm
        monkeypatch.setattr(module, "_blockscaled_kernel_cache", {})
        monkeypatch.setattr(module, "Sm100BlockScaledGroupedGemmKernel", Mock())
        monkeypatch.setattr(module, "get_num_sm", lambda _: 128)
        monkeypatch.setattr(module, "get_max_active_clusters", lambda *_: 128)
        overrides = dict(
            weight=tensor(torch.uint8, (1, 128, 128)),
            weight_sf=tensor(torch.uint8, (1, 128, 8)),
            activation=tensor(torch.uint8, (128, 128)),
            activation_sf=tensor(torch.uint8, (128, 8)),
            output=tensor(torch.bfloat16, (128, 128)),
            alpha=tensor(torch.float32, (1,)),
            token_mapping=tensor(torch.int32, (128, 1)),
            expert_idx=tensor(torch.int32, (1,)),
            mn_limit=tensor(torch.int32, (1,)),
            num_tiles=tensor(torch.int32, (1,)),
            num_tokens=128,
            mma_tiler_mn=(128, 128),
            use_dynamic_scheduler=False,
        )
    else:
        fn = module._get_compiled_kernel
        monkeypatch.setattr(module, "_kernel_cache", {})
        kernel = Mock()
        kernel.return_value.threads_per_cta = 256
        monkeypatch.setattr(module, "Sm100W4A16GroupedGemmKernel", kernel)
        overrides = dict(m=128, mma_tiler_mnk=(128, 128, 128))
    args = {
        name: None
        for name, p in signature(fn).parameters.items()
        if p.default is p.empty
    }
    args.update(cluster_shape_mn=(1, 1), **overrides)
    return lambda: fn(**args)


@pytest.mark.parametrize("backend", ["moe_finalize", "moe_swap_ab", "moe_w4a16"])
def test_backend_miss_waits_for_ffi_compile(monkeypatch, backend):
    pytest.importorskip("cutlass")
    from flashinfer.jit import cute_dsl_core as core

    module = import_module(f"flashinfer.fused_moe.cute_dsl.blackwell.{backend}")
    launch = _backend_call(monkeypatch, module)
    _, gather, args = _grouped_getter(
        monkeypatch,
        "gather",
        "blockscaled_contiguous_gather_grouped_gemm_act_fusion",
        "BlockScaledContiguousGatherGroupedGemmKernel",
    )
    lock = core._compile_lock
    reached = Event()
    gather_thread = current_thread()

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                reached.set()
                lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    def compile_kernel(*args, **kwargs):
        nonlocal future
        if current_thread() is gather_thread:
            # The worker may also use TVM-FFI, so identify the gather by thread.
            future = worker.submit(launch)
            future.add_done_callback(lambda _: reached.set())
            assert reached.wait(timeout=10)
            if future.done():
                future.result()
                pytest.fail("Backend compilation bypassed the shared lock")
        return Mock()

    monkeypatch.setattr(core, "_compile_lock", ObservedLock())
    compiler = Mock(side_effect=compile_kernel)
    monkeypatch.setattr(module.cute, "compile", compiler)
    future = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        gather(**args)
        future.result(timeout=10)
    assert compiler.call_count == 2
    monkeypatch.setattr(core, "_compile_lock", None)
    launch()
    assert compiler.call_count == 2
