"""flashinfer-jit-cache provider for the delta-rule GDN prefill kernels.

The SM90 and SM12x prefill kernels and the SM10x/SM11x context-parallel (CP)
stages compile through ``delta_rule_dsl.custom_compile_cache.cached_compile``,
which names each kernel by a hash of its compile key. That key is derived from
the call's arguments in several entry points, so the export does not rebuild
it: it runs ``chunk_gated_delta_rule`` on CPU tensors against a simulated
device and records every compile ``cached_compile`` would persist. The
recorded compile is the one a runtime miss performs (fake tensors with the
call's layouts), so names and objects match by construction.

The calls are vLLM's FlashInfer GDN prefill warmup forms
(``_warmup_flashinfer_prefill_variants``): FP32 and BF16 state pools with and
without checkpoints, read/write slot indices, CP and non-CP, for 16 key heads
with 32, 48 or 64 value heads at tensor parallelism 1, 2, 4 and 8. CP is
forced on and off because whether ``use_cp="auto"`` takes it depends on the
SM count; for every SM count of ``_SM_COUNTS`` each arch's SM-count-dependent
kernel choices are covered.
"""

import contextlib
import functools
import itertools
import sys
import types
from unittest import mock

import torch

from ..jit.cute_dsl_aot import CuteDslAOTOperation
from ..jit.cute_dsl_core import JitSpecCuteDsl, _hash_source_files
from .gdn_prefill_aot import blackwell_runtime_supported

_CAPABILITIES = {
    "sm90a": (9, 0),
    "sm100a": (10, 0),
    "sm103a": (10, 3),
    "sm110a": (11, 0),
    "sm120a": (12, 0),
    "sm121a": (12, 1),
}
# SM counts of the shipping parts; they pick the CP fixup kernel on SM10x.
_SM_COUNTS = {
    "sm90a": (132,),
    "sm100a": (148,),
    "sm103a": (148, 160),
    "sm110a": (20,),
    "sm120a": (188,),
    "sm121a": (48,),
}
# CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, which the DSL reads
# while compiling a kernel launched with min_blocks_per_mp > 1.
_MAX_SMEM_PER_SM = {
    "sm90a": 233472,
    "sm100a": 233472,
    "sm103a": 233472,
    "sm110a": 233472,
    "sm120a": 102400,
    "sm121a": 102400,
}
_BLACKWELL_ARCHS = frozenset({"sm100a", "sm103a", "sm110a"})
_MODEL_HEADS = ((16, 32), (16, 48), (16, 64))
_TP_SIZES = (1, 2, 4, 8)
_HEAD_DIM = 128
_STATE_DTYPES = (torch.float32, torch.bfloat16)


@contextlib.contextmanager
def _simulated_device(capability, num_sms):
    """Answer FlashInfer's device queries as ``capability`` with ``num_sms``.

    Queries resolve through ``torch.cuda`` and through FlashInfer helpers
    imported by name into many modules; every alias of those helpers is
    replaced. CP plans hold the answers' choices, so none crosses the boundary.
    """
    import cuda.bindings.driver as cuda_driver

    from .. import utils
    from . import device_target
    from .delta_rule_dsl import helpers, varlen_helper

    props = types.SimpleNamespace(
        name="jit-cache export",
        major=capability[0],
        minor=capability[1],
        multi_processor_count=num_sms,
    )
    replacements = {
        id(utils.get_compute_capability): lambda *_: capability,
        id(utils.get_device_properties): lambda *_: props,
        id(utils.get_device_sm_count): lambda *_: num_sms,
        id(utils.get_device_name): lambda *_: props.name,
        id(helpers.get_device_nsmid): lambda *_: num_sms,
        id(varlen_helper.current_cu_stream): lambda *_: cuda_driver.CUstream(0),
        id(device_target.gdn_device_target): lambda *_: device_target.GdnDeviceTarget(
            device_index=0,
            arch=device_target._arch_string(*capability),
            major=capability[0],
            minor=capability[1],
            num_sms=num_sms,
            use_packed_fma=capability[0] >= 10,
        ),
    }
    with contextlib.ExitStack() as stack:
        for name, value in (
            ("get_device_properties", lambda *_a, **_k: props),
            ("get_device_capability", lambda *_a, **_k: capability),
            ("get_device_name", lambda *_a, **_k: props.name),
            ("current_device", lambda: 0),
            ("current_stream", lambda *_a, **_k: types.SimpleNamespace(cuda_stream=0)),
            ("is_current_stream_capturing", lambda: False),
        ):
            stack.enter_context(mock.patch.object(torch.cuda, name, value))
        for module in list(sys.modules.values()):
            if not getattr(module, "__name__", "").startswith("flashinfer."):
                continue
            for attr, value in list(vars(module).items()):
                if id(value) in replacements:
                    stack.enter_context(
                        mock.patch.object(module, attr, replacements[id(value)])
                    )
        varlen_helper.clear_cp_plans()
        stack.callback(varlen_helper.clear_cp_plans)
        yield


def _forms():
    """(heads, state dtype, use_cp) of every vLLM warmup form."""
    pairs = sorted(
        {(hq // tp, hv // tp) for hq, hv in _MODEL_HEADS for tp in _TP_SIZES}
    )
    return itertools.product(pairs, _STATE_DTYPES, (True, False))


def _run_warmup(heads, state_dtype, use_cp):
    """vLLM's warmup calls (packed FP32 state, then the pool variants)."""
    from ..gdn_prefill import chunk_gated_delta_rule

    hq, hv = heads
    t, d = 64, _HEAD_DIM
    q = torch.zeros(t, hq, d, dtype=torch.bfloat16)
    k = torch.zeros(t, hq, d, dtype=torch.bfloat16)
    v = torch.zeros(t, hv, d, dtype=torch.bfloat16)
    g = torch.ones(t, hv)
    beta = torch.ones(t, hv)
    pool = torch.zeros(1, hv, d, d, dtype=state_dtype)
    cu_seqlens = torch.tensor([0, t], dtype=torch.int32)
    common = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        backend="flashinfer",
    )
    chunk_gated_delta_rule(
        initial_state=pool.to(torch.float32), use_cp=use_cp, **common
    )
    checkpoints = torch.zeros(4, hv, d, d, dtype=state_dtype)[:1]
    slots = torch.zeros(1, dtype=torch.int32)
    for write, (ckpt, ckpt_slots) in itertools.product(
        (None, slots),
        (
            (None, None),
            (checkpoints, None),
            (checkpoints, torch.zeros(1, dtype=torch.int64)),
        ),
    ):
        if (use_cp and write is not None) or (write is None and ckpt_slots is not None):
            continue
        chunk_gated_delta_rule(
            initial_state=pool,
            output_state=pool,
            state_indices=slots,
            output_state_indices=write,
            state_checkpoints=ckpt,
            checkpoint_cu_starts=(torch.tensor([0, 1]) if ckpt is not None else None),
            checkpoint_every_n_tokens=t if ckpt is not None else 0,
            checkpoint_state_indices=ckpt_slots,
            use_cp=use_cp,
            **common,
        )


def _gdn_function_caches():
    """The ``functools`` caches defined in the GDN prefill modules.

    Several are keyed by device index alone (compile options, the Blackwell
    compiled-kernel cache), so they hold the simulated device's answers.
    """
    for module in list(sys.modules.values()):
        name = getattr(module, "__name__", "")
        if name == __name__ or not (
            name == "flashinfer.gdn_prefill"
            or name.startswith("flashinfer.gdn_kernels.")
        ):
            continue
        for value in list(vars(module).values()):
            if getattr(value, "__module__", None) == name and hasattr(
                value, "cache_clear"
            ):
                yield value


@contextlib.contextmanager
def _isolated_caches():
    """Capture from empty caches and leave none of the capture behind.

    A warm entry would skip the compile the capture records; a captured entry
    (a no-op kernel, a simulated arch) would serve later real calls.
    """
    from .delta_rule_dsl import custom_compile_cache

    compiled = dict(custom_compile_cache._in_mem_compile_cache)
    for cached in _gdn_function_caches():
        cached.cache_clear()
    custom_compile_cache._in_mem_compile_cache.clear()
    try:
        yield
    finally:
        for cached in _gdn_function_caches():
            cached.cache_clear()
        custom_compile_cache._in_mem_compile_cache.clear()
        custom_compile_cache._in_mem_compile_cache.update(compiled)


@functools.cache
def _captured(arch):
    """``{(module, kernel name): (compile_fn, key files)}`` of every form on ``arch``."""
    # Import every kernel module first: the patches below replace names that
    # modules imported, so a module imported later would escape them.
    from .. import gdn_prefill  # noqa: F401
    from ..jit import cute_dsl_core
    from .delta_rule_dsl import custom_compile_cache

    kernels = {}

    def record(module, name, compile_fn, key_files):
        kernels.setdefault((module, name), (compile_fn, tuple(key_files)))
        return lambda *args, **kwargs: None

    def skip(*args, **kwargs):
        # Other jit-cache modules (the non-CP SM10x prefill) are not ours.
        return lambda *args, **kwargs: None

    with contextlib.ExitStack() as stack:
        stack.enter_context(_isolated_caches())
        stack.enter_context(
            mock.patch.object(custom_compile_cache, "_capture_hook", record)
        )
        build_and_load = cute_dsl_core.build_and_load_cute_dsl_kernel
        for module in list(sys.modules.values()):
            if getattr(module, "__name__", "").startswith("flashinfer.") and (
                getattr(module, "build_and_load_cute_dsl_kernel", None)
                is build_and_load
            ):
                stack.enter_context(
                    mock.patch.object(module, "build_and_load_cute_dsl_kernel", skip)
                )
        for num_sms in _SM_COUNTS[arch]:
            with _simulated_device(_CAPABILITIES[arch], num_sms):
                for form in _forms():
                    _run_warmup(*form)
    return kernels


def _configs(module_name, arch):
    if arch in _BLACKWELL_ARCHS and not blackwell_runtime_supported():
        return {}
    return {
        name: (arch, name) for module, name in _captured(arch) if module == module_name
    }


def _make_spec(module_name, key):
    arch, name = key
    compile_fn, key_files = _captured(arch)[(module_name, name)]

    def export_compile_fn():
        from cutlass.base_dsl.runtime import cuda as cuda_helpers

        attribute = cuda_helpers.cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR

        def device_attribute(requested, device_id=0):
            if requested != attribute:
                raise RuntimeError(f"jit-cache export cannot answer {requested}")
            return _MAX_SMEM_PER_SM[arch]

        with mock.patch.object(cuda_helpers, "get_device_attribute", device_attribute):
            return compile_fn()

    return JitSpecCuteDsl(
        module_name, name, export_compile_fn, _hash_source_files(key_files)
    )


# The export pickles operations into its worker processes: no closures.
GDN_DELTA_RULE_DSL_AOT_OPERATIONS = (
    CuteDslAOTOperation(
        "gdn_delta_rule_dsl",
        frozenset({"sm90a", "sm120a", "sm121a"}),
        functools.partial(_configs, "gdn_delta_rule_dsl"),
        functools.partial(_make_spec, "gdn_delta_rule_dsl"),
    ),
    CuteDslAOTOperation(
        "gdn_delta_rule_dsl_blackwell",
        _BLACKWELL_ARCHS,
        functools.partial(_configs, "gdn_delta_rule_dsl_blackwell"),
        functools.partial(_make_spec, "gdn_delta_rule_dsl_blackwell"),
    ),
)
