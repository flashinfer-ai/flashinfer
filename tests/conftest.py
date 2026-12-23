import json
import os
import subprocess
import sys
import traceback
import types
from pathlib import Path
from typing import Any, Dict, Set


def _configure_cute_dsl_cache_dir():
    if "CUTE_DSL_CACHE_DIR" not in os.environ:
        workspace_base = Path(
            os.environ.get("FLASHINFER_WORKSPACE_BASE", Path.home().as_posix())
        ).expanduser()
        os.environ["CUTE_DSL_CACHE_DIR"] = str(
            workspace_base / ".cache" / "flashinfer" / "cute_dsl"
        )


_configure_cute_dsl_cache_dir()


def _prefer_cublaslt_on_windows():
    # PyTorch's Windows build ignores torch.backends.cuda.preferred_blas_library();
    # only this variable, read when torch is imported, selects cuBLASLt there.
    # The bit-exact W4A16 MoE oracle needs cuBLASLt for its no-split-K GEMM.
    if os.name == "nt":
        os.environ.setdefault("TORCH_BLAS_PREFER_CUBLASLT", "1")


_prefer_cublaslt_on_windows()

import pytest
import torch
from torch.torch_version import TorchVersion
from torch.torch_version import __version__ as torch_version


def _patch_cutlass_dsl_operand_major_mode():
    try:
        import cutlass.cute as cute
        from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
    except ImportError:
        return
    if not hasattr(cute.nvgpu, "OperandMajorMode"):
        cute.nvgpu.OperandMajorMode = OperandMajorMode


_patch_cutlass_dsl_operand_major_mode()

import flashinfer
from flashinfer.jit import JitSpec, JitSpecNvcc, MissingJITCacheError

pytest_plugins = [
    "tests.infra.test_helpers.parametrize",
    "tests.infra.test_helpers.cuda_matmul",
]

# Global tracking for JIT cache coverage
# Store tuples of (test_name, module_name, spec_info)
_MISSING_JIT_CACHE_MODULES: Set[tuple] = set()

# File path for aggregating JIT cache info across multiple pytest runs
_JIT_CACHE_REPORT_FILE = os.environ.get("FLASHINFER_JIT_CACHE_REPORT_FILE", None)

TORCH_COMPILE_FNS = [
    flashinfer.activation.silu_and_mul,
    flashinfer.activation.gelu_and_mul,
    flashinfer.activation.gelu_tanh_and_mul,
    flashinfer.cascade.merge_state,
    flashinfer.cascade.merge_state_in_place,
    flashinfer.cascade.merge_states,
    flashinfer.cascade.MultiLevelCascadeAttentionWrapper.run,
    flashinfer.cascade.BatchDecodeWithSharedPrefixPagedKVCacheWrapper.forward,
    flashinfer.cascade.BatchPrefillWithSharedPrefixPagedKVCacheWrapper.forward,
    flashinfer.decode.single_decode_with_kv_cache,
    flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper.run,
    flashinfer.gemm.bmm_fp8,
    flashinfer.gemm.SegmentGEMMWrapper.run,
    flashinfer.norm.rmsnorm,
    flashinfer.norm.fused_add_rmsnorm,
    flashinfer.norm.gemma_rmsnorm,
    flashinfer.norm.gemma_fused_add_rmsnorm,
    flashinfer.page.append_paged_kv_cache,
    flashinfer.prefill.single_prefill_with_kv_cache,
    flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper.run,
    flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper.run,
    flashinfer.quantization.packbits,
    flashinfer.rope.apply_rope,
    flashinfer.rope.apply_rope_inplace,
    flashinfer.rope.apply_rope_pos_ids,
    flashinfer.rope.apply_rope_pos_ids_inplace,
    flashinfer.rope.apply_llama31_rope,
    flashinfer.rope.apply_llama31_rope_inplace,
    flashinfer.rope.apply_llama31_rope_pos_ids,
    flashinfer.rope.apply_llama31_rope_pos_ids_inplace,
    flashinfer.sampling.sampling_from_probs,
    flashinfer.sampling.sampling_from_logits,
    flashinfer.sampling.top_p_sampling_from_probs,
    flashinfer.sampling.top_k_sampling_from_probs,
    flashinfer.sampling.min_p_sampling_from_probs,
    flashinfer.sampling.top_k_top_p_sampling_from_probs,
    flashinfer.sampling.top_p_renorm_probs,
    flashinfer.sampling.top_k_renorm_probs,
    flashinfer.sampling.top_k_mask_logits,
    flashinfer.sampling.chain_speculative_sampling,
]

_TORCH_COMPILE_CACHE: Dict[str, Any] = dict()


def _missing_jit_cache_spec_info(spec: JitSpec) -> Dict[str, Any]:
    """Return report metadata without assuming a particular JIT backend."""
    if isinstance(spec, JitSpecNvcc):
        return {
            "name": spec.name,
            "sources": [str(s) for s in spec.sources],
            "needs_device_linking": spec.needs_device_linking,
            "aot_path": str(spec.aot_path),
        }
    return {
        "name": spec.name,
        "artifact_path": str(spec.get_library_path()),
    }


def _set_torch_compile_options():
    import torch._dynamo.config

    torch._dynamo.config.cache_size_limit = 128


def _monkeypatch_add_torch_compile(func):
    """
    Replace the given function with its torch.compile version.
    """

    from torch._library.custom_ops import CustomOpDef

    if type(func) is types.FunctionType:
        fn = func
    elif isinstance(func, CustomOpDef):
        fn = func._init_fn
    else:
        raise ValueError(f"Unsupported fn type {type(func)}")

    fullname = fn.__module__ + "." + fn.__qualname__
    components = fullname.split(".")
    assert components[0] == "flashinfer"
    module = flashinfer
    for component in components[1:-1]:
        module = getattr(module, component)
    if not hasattr(module, components[-1]):
        raise ValueError(f"Failed to monkeypatch: {fullname}")

    def wrapper(*args, **kwargs):
        compiled = _TORCH_COMPILE_CACHE.get(fullname)
        if compiled is None:
            # Warmup -- JIT compile / import the kernels.
            #
            # From user side, users also need to warmup the model beforehand,
            # as suggested by PyTorch Cuda Graph docs (not sure if it's also
            # recommended for torch.compile as well.)
            #
            # For the convenience of FlashInfer testing, we do the warmup here,
            # on the first run of the function. The caveat is that the first
            # call will run twice: once to warmup, and another through the
            # compiled version.
            func(*args, **kwargs)

            # Compile
            compiled = torch.compile(
                func,
                fullgraph=True,
                backend="inductor",
                mode="max-autotune-no-cudagraphs",
            )
            _TORCH_COMPILE_CACHE[fn.__name__] = compiled

        return compiled(*args, **kwargs)

    setattr(module, fn.__name__, wrapper)
    print("Applied torch.compile to", fullname)


def pytest_addoption(parser):
    """GPU resource selection and moe_ep backend options."""
    parser.addoption(
        "--gpu-resources-mode",
        choices=("all", "single", "multi"),
        default="all",
        help="Select ordinary or declared distributed GPU cases without launching ranks",
    )
    parser.addoption(
        "--backend",
        action="store",
        default=None,
        help="moe_ep backend to exercise (nccl_ep / nixl_ep / both); "
        "consumed by tests/moe_ep/test_moe_ep_layer_multirank.py",
    )


def pytest_configure(config):
    _install_guardword_checks(config)
    if os.environ.get("FLASHINFER_TEST_TORCH_COMPILE", "0") == "1":
        if torch_version < TorchVersion("2.4"):
            pytest.skip("torch.compile requires torch >= 2.4")
        _set_torch_compile_options()
        for fn in TORCH_COMPILE_FNS:
            _monkeypatch_add_torch_compile(fn)
    # moe_ep markers (Part B of the EP API design integration).
    config.addinivalue_line(
        "markers", "nvep: requires a moe_ep-enabled install (default)"
    )
    config.addinivalue_line(
        "markers",
        "gpu_resources(count, launcher='self', ranks=None): physical GPUs and process launcher",
    )
    config.addinivalue_line("markers", "gpu: requires at least one CUDA GPU")
    config.addinivalue_line("markers", "megamoe_bi: strict MegaMoE BI qualification")
    config.addinivalue_line("markers", "arch_blackwell: requires sm_100 or sm_103")
    config.addinivalue_line("markers", "arch_hopper: requires sm_90 (Hopper)")
    config.addinivalue_line("markers", "arch_rubin: requires sm_107 (Rubin)")
    config.addinivalue_line(
        "markers", "arch_sm120: requires sm_120/sm_121 (Blackwell-consumer)"
    )
    config.addinivalue_line(
        "markers",
        "long_running: prioritize runnable units from this source over normal work",
    )
    config.addinivalue_line(
        "markers",
        "node_exclusive: run this whole file alone across the allocation, after "
        "parallel work; GPU visibility is declared separately; use for allocation-wide "
        "requirements such as multi-GPU execution or host-memory OOM risk",
    )
    config.addinivalue_line(
        "markers", "gpu_exclusive: run this whole test file alone on its assigned GPU"
    )
    config.addinivalue_line(
        "markers", "host_memory_heavy: serialize this file with other host-heavy files"
    )
    config.addinivalue_line(
        "markers",
        "shard_group(name): keep marked nodes from one source in one pytest batch",
    )


# What installing the guardword checks printed, for the report header.
_GUARDWORD_LINES = []


def _install_guardword_checks(config):
    # Does nothing outside NVIDIA; see "Guardword Hooks" in CONTRIBUTING.md.
    # Not in the report header, which -q and --no-header skip; once per run,
    # not in each pytest-xdist worker.
    if hasattr(config, "workerinput"):
        return
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "infra" / "guardword_hooks.py"
    if not script.is_file():
        return
    result = subprocess.run(
        [sys.executable, str(script), "ensure"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    _GUARDWORD_LINES[:] = result.stderr.splitlines()


def pytest_report_header(config):
    return _GUARDWORD_LINES or None


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Deselect incompatible EP runtimes and skip unavailable GPU configurations."""
    # Deselect before the sharding plugin exports collected nodes.
    cuda_version = torch.version.cuda
    try:
        cuda_major = int(cuda_version.split(".")[0]) if cuda_version else None
    except ValueError:
        cuda_major = None
    if cuda_major is not None and cuda_major < 13:
        deselected = [
            item for item in items if "require_ep_cuda13" in item.fixturenames
        ]
        if deselected:
            config.hook.pytest_deselected(items=deselected)
            items[:] = [
                item for item in items if "require_ep_cuda13" not in item.fixturenames
            ]

    nvep_built = False
    try:
        from importlib import import_module

        nvep_built = bool(import_module("flashinfer.moe_ep").available_backends())
    except ImportError:
        pass

    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    cc = (
        torch.cuda.get_device_capability(0)
        if torch.cuda.is_available() and ngpu > 0
        else (0, 0)
    )

    from scripts.infra.test_sharding.gpu_resources import (
        RESOURCE_SKIP_PREFIX,
        matches_gpu_mode,
        launched_rank_count,
        resources_for_item,
    )

    mode = config.getoption("gpu_resources_mode")
    collecting_resources = (
        config.getoption("--flashinfer-collection-json", default=None) is not None
    )
    native_batch = config.getoption("--flashinfer-node-file", default=None) is not None
    native_run = collecting_resources or native_batch
    has_bi = any(item.get_closest_marker("megamoe_bi") for item in items)
    direct_ep_world = (
        launched_rank_count("torchrun") if has_bi and not native_run else 0
    )
    selected, excluded = [], []
    for item in items:
        matches_mode = matches_gpu_mode(item, mode)
        if direct_ep_world > 1 and item.get_closest_marker("megamoe_bi"):
            params = getattr(getattr(item, "callspec", None), "params", {})
            matches_mode = matches_mode and (
                params.get("ep_world_size", direct_ep_world) == direct_ep_world
            )
        (selected if matches_mode else excluded).append(item)
    if excluded:
        config.hook.pytest_deselected(items=excluded)
        items[:] = selected
    if native_run and has_bi:
        from tests.moe_ep.qualify_batch_invariant import configure_native_qualification

        configure_native_qualification(config, items, cc, collecting_resources)
    for item in items:
        if "nvep" in item.keywords and not nvep_built:
            item.add_marker(
                pytest.mark.skip(
                    reason="no moe_ep backend built (EP builds by default; "
                    "check install log for skipped-backend warnings)"
                )
            )
        resources = resources_for_item(item)
        if resources is not None and not collecting_resources:
            if resources.launcher == "self":
                if ngpu < resources.count:
                    item.add_marker(
                        pytest.mark.skip(
                            reason=RESOURCE_SKIP_PREFIX
                            + f"requires {resources.count} physical GPUs"
                        )
                    )
            elif launched_rank_count(resources.launcher) < resources.ranks:
                reason = (
                    RESOURCE_SKIP_PREFIX
                    + f"requires {resources.launcher} launch with at least {resources.ranks} ranks"
                )
                if os.environ.get("FAIL_ON_DISTRIBUTED_SKIP") == "1":
                    raise pytest.UsageError(f"{item.nodeid}: {reason}")
                item.add_marker(pytest.mark.skip(reason=reason))
        # Explicitly launched external groups retain their backend's physical
        # device checks, including the opt-in single-GPU Gloo sharing mode.
        # SM100 kernels cannot compile for Rubin (10.7).
        if "arch_blackwell" in item.keywords and (cc < (10, 0) or cc >= (10, 7)):
            item.add_marker(pytest.mark.skip(reason="needs sm_100/sm_103 (Blackwell)"))
        # Exactly sm_107: the Rubin mega kernels compile for sm_107a only.
        if "arch_rubin" in item.keywords and cc != (10, 7):
            item.add_marker(pytest.mark.skip(reason="needs sm_107 (Rubin)"))
        elif "arch_rubin" in item.keywords:
            from flashinfer.cute_dsl.availability import (
                is_cute_dsl_arch_supported,
            )

            if not is_cute_dsl_arch_supported(10, 7, native_only=True):
                item.add_marker(
                    pytest.mark.skip(
                        reason="installed CuTe DSL cannot natively target sm_107"
                    )
                )
        # Exactly sm_90: the SM90 mega kernels are Hopper-only (Blackwell
        # hosts use the sm_100 tree's kernels instead).
        if "arch_hopper" in item.keywords and cc != (9, 0):
            item.add_marker(pytest.mark.skip(reason="needs sm_90 (Hopper)"))
        # Exactly the sm_12x family (Blackwell-consumer): the SM120 swap-AB
        # mega kernel's warp-level MMA path targets sm_120/sm_121 only.
        if "arch_sm120" in item.keywords and cc[0] != 12:
            item.add_marker(pytest.mark.skip(reason="needs sm_120/sm_121"))


def is_cuda_oom_error_str(e: str) -> bool:
    return "CUDA" in e and "out of memory" in e


def _release_cuda_oom(e: BaseException) -> bool:
    """Return whether ``e`` or a linked exception is a CUDA OOM; if so, free its frames.

    torch.testing.assert_close re-raises an OOM from inside its comparison as a
    RuntimeError caused by the OOM, so both ``__cause__`` and ``__context__`` are
    followed. The skip exception keeps these exceptions alive, and their
    tracebacks would keep the test's frames and GPU tensors allocated into the
    tests that follow.
    """
    chain: list[BaseException] = []
    pending: list[BaseException | None] = [e]
    while pending:
        x = pending.pop()
        if x is None or any(x is seen for seen in chain):
            continue
        chain.append(x)
        pending += [x.__cause__, x.__context__]
    if not any(
        isinstance(x, torch.cuda.OutOfMemoryError) or is_cuda_oom_error_str(str(x))
        for x in chain
    ):
        return False
    for x in chain:
        traceback.clear_frames(x.__traceback__)
    return True


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    # skip OOM error and missing JIT cache errors
    try:
        yield
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if os.environ.get("FLASHINFER_STRICT_MOE_EP_TESTS") == "1":
            raise
        if _release_cuda_oom(e):
            pytest.skip("Skipping due to OOM")
        elif isinstance(e, MissingJITCacheError):
            # Record the test that was skipped due to missing JIT cache
            test_name = item.nodeid
            spec = e.spec
            module_name = spec.name if spec else "unknown"

            # Create a dict with module info for reporting
            spec_info = _missing_jit_cache_spec_info(spec) if spec else None

            _MISSING_JIT_CACHE_MODULES.add((test_name, module_name, str(spec_info)))
            pytest.skip(f"Skipping due to missing JIT cache for module: {module_name}")
        else:
            raise


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Generate JIT cache coverage report at the end of test session"""
    if not _MISSING_JIT_CACHE_MODULES:
        return  # No missing modules

    # If report file is specified, write to file for later aggregation
    # Otherwise, print summary directly
    if _JIT_CACHE_REPORT_FILE:
        from filelock import FileLock

        # Convert set to list for JSON serialization
        data = [
            {"test_name": test_name, "module_name": module_name, "spec_info": spec_info}
            for test_name, module_name, spec_info in _MISSING_JIT_CACHE_MODULES
        ]

        # Use file locking to handle concurrent writes from multiple pytest processes
        Path(_JIT_CACHE_REPORT_FILE).parent.mkdir(parents=True, exist_ok=True)
        lock_file = _JIT_CACHE_REPORT_FILE + ".lock"
        with FileLock(lock_file), open(_JIT_CACHE_REPORT_FILE, "a") as f:
            for entry in data:
                f.write(json.dumps(entry) + "\n")
        return

    # Single pytest run - print summary directly
    terminalreporter.section("flashinfer-jit-cache Package Coverage Report")
    terminalreporter.write_line("")
    terminalreporter.write_line(
        "This report shows the coverage of the flashinfer-jit-cache package."
    )
    terminalreporter.write_line(
        "Tests are skipped when required modules are not found in the installed JIT cache."
    )
    terminalreporter.write_line("")
    terminalreporter.write_line(
        f"⚠️  {len(_MISSING_JIT_CACHE_MODULES)} test(s) skipped due to missing JIT cache modules:"
    )
    terminalreporter.write_line("")

    # Group by module name
    module_to_tests = {}
    for test_name, module_name, spec_info in _MISSING_JIT_CACHE_MODULES:
        if module_name not in module_to_tests:
            module_to_tests[module_name] = {"tests": [], "spec_info": spec_info}
        module_to_tests[module_name]["tests"].append(test_name)

    for module_name in sorted(module_to_tests.keys()):
        info = module_to_tests[module_name]
        terminalreporter.write_line(f"Module: {module_name}")
        terminalreporter.write_line(f"  Spec: {info['spec_info']}")
        terminalreporter.write_line(f"  Affected tests ({len(info['tests'])}):")
        for test in sorted(info["tests"]):
            terminalreporter.write_line(f"    - {test}")
        terminalreporter.write_line("")

    terminalreporter.write_line(
        "These tests require JIT compilation but FLASHINFER_DISABLE_JIT=1 was set."
    )
    terminalreporter.write_line(
        "To improve coverage, add the missing modules to the flashinfer-jit-cache build configuration."
    )
