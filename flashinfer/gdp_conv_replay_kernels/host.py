# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side launch policy and input checks shared by the conv, the replay GDP and the fused kernel."""
from __future__ import annotations

import functools
import re

import torch

from .conv_math import C_HEAD, DK, DV, WIDTH

# CTAs per SM at the serving occupancy (limited by shared memory): resident slots = 4 x SMs, the CTAs that run at
# once. Items beyond that run in later waves; the kernels pick wave-dependent forms (CLC claiming, early history
# loads, EVICT_FIRST) by items / resident slots.
SLOTS_PER_SM = 4

# stochastic_rounding modes of gdp_conv_replay and gdp_conv_replay_materialize (None = "none").
STOCHASTIC_ROUNDING_MODES = ("shared_value", "none")
_SR_SCHEME = ("shared_value: one 32-bit random value per step shared by every element, from `seed`; Philox is not "
              "supported")


def stochastic_rounding_enabled(mode):
    """The kernels' stochastic-rounding flag for a stochastic_rounding mode: "shared_value" -> True, None / "none" ->
    False. Any other value raises (TypeError if not a str or None, ValueError for an unknown string)."""
    if mode is None:
        return False
    if not isinstance(mode, str):
        raise TypeError(f"stochastic_rounding must be a str or None, got {type(mode).__name__} {mode!r}; supported: "
                        f"\"shared_value\", \"none\" or None ({_SR_SCHEME})")
    if mode not in STOCHASTIC_ROUNDING_MODES:
        raise ValueError(f"stochastic_rounding={mode!r} is not supported; supported: \"shared_value\", \"none\" or "
                         f"None ({_SR_SCHEME})")
    return mode == "shared_value"


def finite_float(value):
    """float(value) for an int or float (not a bool) that converts to a finite float, else None (an int too large for a
    float, e.g. 10**400, included)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        v = float(value)
    except OverflowError:
        return None
    return v if abs(v) < float("inf") else None


def check_g_clamp(g_clamp):
    """gdp_conv_replay's g_clamp as the kernels' compile-time float: None (no clamp), or a c in FP32's normal range
    [2^-126, FP32 max] (int or float) -> float(c), applied in FP32. A bool or any other type raises TypeError; NaN, inf,
    c <= 0, c below 2^-126 (sub-normal in FP32) and c above FP32's range (an int too large for a float included) raise
    ValueError."""
    if g_clamp is None:
        return None
    if isinstance(g_clamp, bool) or not isinstance(g_clamp, (int, float)):
        raise TypeError(f"g_clamp must be None or a positive finite float, got {type(g_clamp).__name__} {g_clamp!r}")
    c = finite_float(g_clamp)
    if c is None or not (float.fromhex("0x1p-126") <= c <= float.fromhex("0x1.fffffep+127")):  # FP32 normal range
        raise ValueError(f"g_clamp must be None or a positive finite float in FP32's normal range [2^-126, FP32 max] "
                         f"(g = max(g, -g_clamp)), got {g_clamp!r}")
    return c


def resident_slots(device):
    """CTA slots resident at once on `device` at the serving occupancy (4 per SM)."""
    return SLOTS_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count


def compile_arch(capability):
    """The GPU architecture the kernels compile for: sm_103a on (10, 3) (B300), else sm_100a."""
    return "sm_103a" if tuple(capability) == (10, 3) else "sm_100a"


def compiling_for_sm103():
    """At trace time: True when the kernel being traced compiles for sm_103 (B300), i.e. for the arch cute.compile was
    given (compile_ffi's compile_arch(capability)), else CUTE_DSL_ARCH. Per-arch code choices made with it are
    compile-time; the device capability, and so the arch, is in every kernel's compile key."""
    from cutlass.cutlass_dsl import BaseDSL
    return str(BaseDSL._get_dsl().get_arch_enum()).startswith("sm_103")


def is_aligned_strided(tensor):
    """Last stride 1; every other stride and the base 16-B aligned."""
    elem_bytes = tensor.element_size()
    return (tensor.stride(-1) == 1 and tensor.data_ptr() % 16 == 0
            and all((stride * elem_bytes) % 16 == 0 for stride in tensor.stride()[:-1]))


def slot_block(tensor):
    """Elements of one slot (line) of a pool tensor: the product of its shape after dim 0."""
    n = 1
    for size in tensor.shape[1:]:
        n *= int(size)
    return n


def is_slot_dense(tensor):
    """The pool-tensor layout every kernel accepts (conv_state, state, k_ring, u_ring, g_ring): each slot's block is
    dense in the tensor's shape (tensor[0] contiguous), and the slot (dim-0) stride is any multiple of 16 B that is at
    least the block, so slots do not overlap. A dense tensor (stride = the block) and a single slot are accepted at any
    block size. The base is 16-B aligned. Strides are independent per tensor, e.g. views of vLLM's [blocks, page]
    mamba pages or of TRT-LLM's [layers, blocks, ssm | conv] pool."""
    if tensor.dim() < 2 or tensor.shape[0] == 0 or tensor.data_ptr() % 16 or not tensor[0].is_contiguous():
        return False
    if tensor.shape[0] == 1 or tensor.stride(0) == slot_block(tensor):
        return True
    stride = tensor.stride(0)
    return stride >= slot_block(tensor) and (stride * tensor.element_size()) % 16 == 0


def slot_stride(tensor):
    """The slot stride (elements) a kernel compiles in for a slot-dense pool tensor: None when the tensor is dense
    (stride = the block, or a single slot), which keeps the dense address math, else tensor.stride(0)."""
    if tensor.shape[0] <= 1 or tensor.stride(0) == slot_block(tensor):
        return None
    return int(tensor.stride(0))


def merge_banks(t):
    """A banked history buffer [pool, H, 2, S, ...] as the kernels' view [pool, H, 2 S, ...] (same memory, no copy:
    bank k's slot s is slot S k + s), or None when dim 2 is not 2 or the banks are not adjacent (bank stride != S x the
    slot stride)."""
    if t.shape[2] != 2 or t.stride(2) != t.shape[3] * t.stride(3):
        return None
    # a view (the banks are adjacent) of a detached alias: it shares t's memory but holds no reference to t itself, so
    # a cache of the view (op._MERGED) does not keep t alive
    return t.detach().flatten(2, 3)


def one_slot_dense(tensor):
    """A single-slot pool tensor viewed with the dense slot stride (the block; same memory, only slot 0 exists), so
    its compiled layout and the dense / strided slot math do not depend on an arbitrary dim-0 stride; any other
    tensor as given."""
    if isinstance(tensor, torch.Tensor) and tensor.dim() >= 2 and tensor.shape[0] == 1 \
            and tensor.stride(0) != slot_block(tensor):
        return tensor.as_strided(tuple(tensor.shape), (slot_block(tensor),) + tuple(tensor.stride()[1:]))
    return tensor


def layout_key(tensor, pool=False):
    """A tensor's part of a compile key: shape and strides; for a pool tensor (conv_state, state, k_ring, u_ring,
    g_ring) the shape without dim 0, the slot count being a run-time extent of the compiled code (pool_ffi_view)."""
    return (tuple(tensor.shape[1:]) if pool else tuple(tensor.shape)), tuple(tensor.stride())


def pool_ffi_view(tensor):
    """The compile-time view of a pool tensor for a TVM-FFI build: dim 0 (the slot count) a run-time extent
    (sym_int32), every stride (the slot stride included) and the inner dims static, 16-B assumed alignment. The
    compiled wrapper checks the inner shape and every stride of each call's tensor; TMA descriptors take the
    extent at launch."""
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack, make_fake_tensor
    dtype = from_dlpack(tensor, assumed_align=16).element_type
    return make_fake_tensor(dtype, (cute.sym_int32(),) + tuple(int(n) for n in tensor.shape[1:]),
                            tuple(int(st) for st in tensor.stride()), assumed_align=16)


def ffi_views_pool(tensors, pool_indices):
    """ffi_views with the tensors at `pool_indices` as pool_ffi_view."""
    views = ffi_views(tensors)
    for i in pool_indices:
        views[i] = pool_ffi_view(tensors[i])
    return views


def check_conv_inputs(x, conv_weight, conv_state, tokens, heads):
    """The conv's inputs, shared by every path: x a BF16 [B*T, >= 704H] view with unit channel stride and 16-B aligned
    rows, conv_weight contiguous 16-B aligned BF16 [704H, 4], conv_state a slot-dense BF16 ring
    [lines, R_c >= T + 2, 704H]."""
    channels = C_HEAD * heads
    if x.dim() != 2 or x.shape[1] < channels or x.stride(1) != 1 or x.dtype != torch.bfloat16 \
            or (x.stride(0) * 2) % 16 or x.data_ptr() % 16:
        raise ValueError("x must be a [B*T, >=704H] BF16 view with unit channel stride and 16-B aligned rows")
    if conv_weight.shape != (channels, WIDTH) or not conv_weight.is_contiguous() \
            or conv_weight.dtype != torch.bfloat16 or conv_weight.data_ptr() % 16:
        raise ValueError("conv_weight must be contiguous, 16-B aligned BF16 [704H, 4]")
    if conv_state.dim() != 3 or conv_state.shape[1] < tokens + WIDTH - 2 or conv_state.shape[2] != channels \
            or not is_slot_dense(conv_state) or conv_state.dtype != torch.bfloat16:
        raise ValueError("conv_state must be a slot-dense BF16 ring [lines, R_c >= T + 2, 704H] (each line contiguous, "
                         "16-B line stride and base)")
    if not all(t.is_cuda and t.device == x.device for t in (x, conv_weight, conv_state)):
        raise ValueError("all tensors must share a CUDA device")


def check_gdp_tensors(batch_size, heads, state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len,
                      ring_start, valid_len, seed, *, flush_min, tokens, write_diagnostic_fp32_u, state_dtypes):
    """The replay state, rings and metadata: dtypes, shapes, layouts, one device, sm_100 / sm_103. The pool tensors
    (state, k_ring, u_ring, g_ring) must be slot-dense (is_slot_dense: any 16-B multiple slot stride), the others
    contiguous; diagnostic_u (the diagnostic FP32 copy of the step's U rows) may have any strides when
    write_diagnostic_fp32_u is False (it is never written). state_dtypes: the checkpoint dtypes the kernel accepts.
    Returns the device capability."""
    # Ranks first, so a wrong-rank tensor raises the ValueError below instead of an IndexError.
    if out.dim() != 4 or k_ring.dim() != 5 or state.dim() != 4:
        raise ValueError(f"requires out [B, T, H, {DV}], k_hist [pool, H, R, 3, {DK}] and state [pool, H, {DV}, {DK}], "
                         f"got out {tuple(out.shape)}, k_hist {tuple(k_ring.shape)}, state {tuple(state.shape)}")
    # R >= 8 + 2T: the canonical minimum (up to 8 + T history entries plus T appends). hist_len stays below
    # flush_min + T, so flush_min <= 9 keeps it within the rings' 8 + T history slots, and flush_min + T - 1 <= 16
    # within the 16 history entries the kernels handle.
    ring_slots = k_ring.shape[2]
    if out.shape[1] != tokens or out.shape[3] != DV or ring_slots < 8 + 2 * tokens or not 1 <= flush_min <= 9 \
            or flush_min + tokens - 1 > 16:
        raise ValueError(f"requires out [B, T, H, {DV}], R >= 8 + 2T = {8 + 2 * tokens} (got {ring_slots}), "
                         "1 <= flush_min <= 9, flush_min + T - 1 <= 16")
    pool = state.shape[0]
    tensors = (state, state_indices, out, diagnostic_u, k_ring, u_ring, g_ring, hist_len, ring_start, valid_len, seed)
    if str(state.dtype).removeprefix("torch.") not in state_dtypes:
        raise ValueError(f"state dtype {state.dtype} is not supported; supported: {', '.join(state_dtypes)}")
    state_dtype = state.dtype
    dtypes = (state_dtype, torch.int32, torch.bfloat16, torch.float32,
              torch.float16, torch.float16, torch.float32, torch.int32, torch.int32, torch.int32, torch.int64)
    shapes = ((pool, heads, DV, DK), (batch_size,), (batch_size, tokens, heads, DV),
              (batch_size, tokens, heads, 3, DV), (pool, heads, ring_slots, 3, DK), (pool, heads, ring_slots, 3, DV),
              (pool, heads, ring_slots), (batch_size,), (batch_size,), (batch_size,), (1,))
    for tensor, dtype, shape in zip(tensors, dtypes, shapes, strict=True):
        pooled = any(tensor is t for t in (state, k_ring, u_ring, g_ring))
        if pooled:
            dense = tuple(tensor.shape) == shape and is_slot_dense(tensor)
        else:
            dense = tensor.is_contiguous() or (tensor is diagnostic_u and not write_diagnostic_fp32_u)
        if tensor.dtype != dtype or tuple(tensor.shape) != shape or not tensor.is_cuda or not dense:
            layout = "slot-dense (each slot contiguous, 16-B slot stride and base)" if pooled else "contiguous"
            raise ValueError(f"expected {layout} CUDA {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)} "
                             f"stride {tuple(tensor.stride())}")
        if tensor.device != out.device:
            raise ValueError("all tensors must share a CUDA device")
    capability = torch.cuda.get_device_capability(out.device)
    if capability not in ((10, 0), (10, 3)):
        raise ValueError("B200/B300 required")
    return capability


def ffi_views(tensors):
    """The compile-time views of `tensors` for a TVM-FFI build (compile_ffi): static layouts as from_dlpack gives them,
    16-B assumed alignment."""
    from cutlass.cute.runtime import from_dlpack
    return [from_dlpack(t, assumed_align=16, enable_tvm_ffi=True) for t in tensors]


def env_stream():
    """The stream placeholder of a TVM-FFI build whose tensors give the stream: the call takes no stream argument and
    launches on the current torch stream of the tensors' device (TVMFFIEnvGetStream)."""
    from cutlass.cute.runtime import make_fake_stream
    return make_fake_stream(use_tvm_ffi_env_stream=True)


def compile_ffi(kernel, arch, *args, ptxas_options=None, cache_key=None):
    """cute.compile for `arch` with TVM-FFI (--enable-tvm-ffi): the compiled function takes torch tensors, Python ints /
    floats (Int32 / Float32) and int pointers directly and checks every tensor's dtype, shape, strides, 16-B alignment
    and device in its compiled wrapper (ValueError / TypeError before anything is launched). Only the host wrapper
    differs from a plain build; the kernel is the same. ptxas_options: extra ptxas options (cute.PtxasOptions, e.g.
    "-O2"), or None for the DSL's defaults. cache_key: see compile_kernel (None: compiled in this process)."""
    return compile_kernel(kernel, arch, *args, ptxas_options=ptxas_options, tvm_ffi=True, cache_key=cache_key)


def compile_kernel(kernel, arch, *args, ptxas_options=None, tvm_ffi=True, cache_key=None):
    """cute.compile of kernel(*args) for `arch` (cute.GPUArch), with TVM-FFI when tvm_ffi (compile_ffi) and the extra
    ptxas options. cache_key: (family, the caller's in-process compile key), or None. With a cache_key and a
    compatible FlashInfer CuTe DSL cache API (_disk_cache_core), the kernel goes through FlashInfer's disk cache
    (disk_cache_name: one on-disk entry per kernel fingerprint and compile-time inputs), so a later process loads the
    exported object instead of compiling; otherwise (standalone package, an older cache API, no cache_key, an
    uncacheable kernel) it is compiled here."""
    import cutlass.cute as cute
    options = (cute.GPUArch(arch),)
    if tvm_ffi:
        options += (cute.EnableTVMFFI(True),)
    if ptxas_options:
        options += (cute.PtxasOptions(ptxas_options),)

    def compile_fn(**compile_options):
        return cute.compile[options](kernel, *args, **compile_options)

    core = _disk_cache_core() if cache_key is not None else None
    name = None if core is None else disk_cache_name(cache_key, kernel, arch, args, ptxas_options, tvm_ffi)
    if name is None:
        return compile_fn()
    # The loaded function takes every parameter of kernel.__call__, also the trailing ones the compile left at their
    # defaults: the callers pass them all (norm_call_args), so it takes the same calls as an in-process one.
    return core.build_and_load_cute_dsl_kernel(
        DISK_CACHE_MODULE if tvm_ffi else DISK_CACHE_MODULE_PLAIN, name, compile_fn, enable_tvm_ffi=bool(tvm_ffi),
        export_compile_fn=functools.partial(compile_fn, no_jit_engine=True),
        **_disk_cache_sources())


# FlashInfer's CuTe DSL disk cache (flashinfer.jit.cute_dsl_core.build_and_load_cute_dsl_kernel), used when the
# package runs inside FlashInfer. One cache module for the whole package: its kernels share most of their sources
# (gdp_stages, ops, _ptx, ...), so a source change invalidates them together anyway. On-disk module directory:
# FLASHINFER_JIT_DIR / "gdp_conv_replay_<arch>_cute_dsl"; FLASHINFER_CUTE_DSL_DISABLE_CACHE=1 turns the cache off.
# The kernels built without TVM-FFI (materialize) have a module of their own: FlashInfer's meta.json records the export
# format, and a module directory whose meta does not match is wiped, so the two formats must not share one.
DISK_CACHE_MODULE = "gdp_conv_replay"
DISK_CACHE_MODULE_PLAIN = "gdp_conv_replay_plain"
# Bumped when the entry naming (disk_cache_name) changes.
DISK_CACHE_FORMAT = 1
# The key files: every package module except dispatch.py (it only picks the knobs, which are in each kernel's key),
# plus FlashInfer's tcgen05 helpers (_umma.U). A change to any of them invalidates the module's entries.
_UNKEYED_SOURCES = ("dispatch.py",)
# CuTe DSL environment variables that change the generated code (they are not cute.compile options).
_CODEGEN_ENV = ("CUTE_DSL_DEBUG", "CUTE_DSL_LINEINFO", "CUTE_DSL_COMPILER_OPT", "CUTE_DSL_ENABLE_ASSERTIONS")
# Set when the caller asks the DSL for compile artifacts (PTX, CUBIN, SASS, IR): a cache hit would write none.
_DUMP_ENV = ("CUTE_DSL_KEEP", "CUTE_DSL_KEEP_IR", "CUTE_DSL_KEEP_PTX", "CUTE_DSL_KEEP_CUBIN", "CUTE_DSL_KEEP_SASS")


@functools.cache
def _disk_cache_core():
    """flashinfer.jit.cute_dsl_core, or None when FlashInfer's JIT package is not importable (standalone package) or
    its build_and_load_cute_dsl_kernel predates the keywords compile_kernel passes (enable_tvm_ffi, export_compile_fn,
    source_sha256; an older FlashInfer): the kernels then compile in process."""
    try:
        from flashinfer.jit import cute_dsl_core
    except ImportError:
        return None
    import inspect
    params = inspect.signature(cute_dsl_core.build_and_load_cute_dsl_kernel).parameters
    if not {"enable_tvm_ffi", "export_compile_fn", "source_sha256"} <= params.keys():
        return None
    return cute_dsl_core


@functools.cache
def disk_cache_key_files():
    """The disk cache's key files (absolute paths, sorted): the package's modules except _UNKEYED_SOURCES, and the
    file of FlashInfer's tcgen05 helper module (_umma.U)."""
    from pathlib import Path
    from ._umma import U
    here = Path(__file__).resolve().parent
    files = [p for p in here.glob("*.py") if p.name not in _UNKEYED_SOURCES]
    return tuple(sorted(str(p) for p in files + [Path(U.__file__).resolve()]))


@functools.cache
def _disk_cache_sources():
    """build_and_load_cute_dsl_kernel's key-file arguments, the hash computed once per process (an edit is seen by
    the next process)."""
    files = disk_cache_key_files()
    try:
        from flashinfer.jit._cute_dsl_source import _hash_source_files
        return dict(extra_key_files=files, source_sha256=_hash_source_files(files))
    except (ImportError, OSError, TypeError, SyntaxError, ValueError):
        return dict(extra_key_files=files)       # FlashInfer hashes them itself (and bypasses the cache on error)


class _Uncacheable(Exception):
    """A value in a kernel's fingerprint with no stable description (its repr has an address)."""


def _describe(obj, seen):
    """A process-independent description of `obj` for a kernel fingerprint; raises _Uncacheable if there is none."""
    import enum
    import types
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return repr(obj)
    if isinstance(obj, (tuple, list)):
        return f"{type(obj).__name__}({','.join(_describe(o, seen) for o in obj)})"
    if isinstance(obj, (set, frozenset)):
        return f"set({','.join(sorted(_describe(o, seen) for o in obj))})"
    if isinstance(obj, dict):
        return f"dict({','.join(sorted(_describe(k, seen) + ':' + _describe(v, seen) for k, v in obj.items()))})"
    if isinstance(obj, (torch.dtype, torch.Size, enum.Enum)):
        return repr(obj)
    if isinstance(obj, type):
        return _describe_class(obj, seen)
    if isinstance(obj, (types.FunctionType, types.BuiltinFunctionType, types.MethodType)):
        # A function patched in from elsewhere (a test's lambda) has another module / qualname.
        return f"fn:{getattr(obj, '__module__', None)}.{getattr(obj, '__qualname__', None)}"
    if isinstance(obj, (staticmethod, classmethod)):
        return f"{type(obj).__name__}({_describe(obj.__func__, seen)})"
    if isinstance(obj, property):
        return f"property({_describe(obj.fget, seen)},{_describe(obj.fset, seen)})"
    if isinstance(obj, functools.cached_property):
        return f"cached_property({_describe(obj.func, seen)})"
    if type(obj).__module__.startswith(__package__):
        if id(obj) in seen:
            return "<cycle>"
        seen = seen | {id(obj)}
        state = vars(obj) if hasattr(obj, "__dict__") else {}
        return f"{_describe_class(type(obj), seen)}{_describe(state, seen)}"
    text = repr(obj)
    if "0x" in text:
        raise _Uncacheable(f"{type(obj).__qualname__}: {text}")
    return f"{type(obj).__module__}.{type(obj).__qualname__}:{text}"


def _describe_class(cls, seen):
    """A class by name; a package class also by its attributes (patched class attributes change the description)."""
    name = f"{cls.__module__}.{cls.__qualname__}"
    if not cls.__module__.startswith(__package__) or id(cls) in seen:
        return name
    seen = seen | {id(cls)}
    parts = []
    for base in cls.__mro__:
        if base.__module__.startswith(__package__):
            parts += [f"{base.__qualname__}.{k}={_describe(v, seen)}" for k, v in sorted(base.__dict__.items())
                      if k not in ("__dict__", "__weakref__", "__doc__", "__module__", "__qualname__",
                                   "__firstlineno__", "__static_attributes__", "_abc_impl")]
    return f"{name}<{';'.join(parts)}>"


def _describe_arg(arg):
    """A compile argument's compile-time part: a tensor view's dtype, shape, strides, alignment and dynamic masks, a
    pointer's dtype, address space and alignment, a scalar's or stream's type (their values are run-time)."""
    from cutlass.cute.runtime import _FakeTensor, _Pointer, _Tensor
    if isinstance(arg, _FakeTensor):
        return ("fake_tensor", str(arg), arg._assumed_align, getattr(arg, "_use_32bit_stride", None))
    if isinstance(arg, _Tensor):
        return ("tensor", str(arg.element_type), tuple(arg.shape), tuple(arg.stride), arg._assumed_align,
                str(arg.memspace), str(arg.dynamic_shapes_mask), str(arg.dynamic_strides_mask),
                getattr(arg, "_use_32bit_stride", None))
    if isinstance(arg, _Pointer):
        return ("pointer", str(arg.dtype), str(arg.memspace), arg._assumed_align)
    state = vars(arg) if hasattr(arg, "__dict__") and type(arg).__module__.startswith("cutlass") else {}
    return (f"{type(arg).__module__}.{type(arg).__qualname__}", repr(sorted(state.items())))


def disk_cache_name(cache_key, kernel, arch, args, ptxas_options, tvm_ffi):
    """The disk cache entry (kernel_name) of a compile: the family (cache_key[0]) and a SHA-256 of everything the
    compile depends on besides the key files' sources: the caller's compile key, the arch (cute.GPUArch), the ptxas
    options (cute.PtxasOptions, e.g. "-O2"), TVM-FFI, every argument's compile-time part (_describe_arg), the kernel
    object's fingerprint (its attributes and its class's, recursively: a class attribute patched at run time gives
    another entry), the CuTe DSL version (cutlass.__version__; FlashInfer's meta.json also checks the installed
    nvidia-cutlass-dsl stack) and the DSL's code-generation environment variables. None (compile in process) when a
    value has no stable description, or when the caller asked the DSL to dump compile artifacts."""
    import hashlib
    import os
    import cutlass
    if any(os.environ.get(name) for name in _DUMP_ENV):
        return None
    family = str(cache_key[0])
    try:
        payload = _describe((DISK_CACHE_FORMAT, tuple(cache_key), str(arch), ptxas_options, bool(tvm_ffi),
                             tuple(_describe_arg(a) for a in args), kernel, str(cutlass.__version__),
                             tuple((name, os.environ.get(name)) for name in _CODEGEN_ENV)), frozenset())
    except _Uncacheable:
        return None
    return f"{family}_{str(arch).replace('_', '')}_{hashlib.sha256(payload.encode()).hexdigest()[:40]}"


@functools.cache
def dsl_version():
    """The installed CuTe DSL's (cutlass.__version__) release as a tuple of ints, e.g. (4, 6, 2)."""
    import cutlass
    return tuple(int(p) for p in re.findall(r"\d+", str(cutlass.__version__))[:3])


def stream_of(device):
    """The current torch stream of `device` as a CUstream."""
    import cuda.bindings.driver as cuda
    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


def check_gated_norm(gated_norm, rows, heads, device):
    """The op's gated_norm=(z, weight, eps) (gated_norm.py): z BF16 [rows, 64 H] with unit column stride and a 16-B
    aligned base and row stride (a column window of the in_proj output), weight contiguous BF16 [64 H] 16-B aligned,
    eps a finite float >= 0. Returns ((z, weight), float(eps)); raises ValueError otherwise."""
    try:
        z, weight, eps = gated_norm
    except (TypeError, ValueError):
        raise ValueError("gated_norm must be (z, weight, eps)") from None
    if not isinstance(z, torch.Tensor) or z.dtype != torch.bfloat16 or tuple(z.shape) != (rows, 64 * heads) \
            or not is_aligned_strided(z) or z.device != device:
        raise ValueError(f"gated_norm z must be a BF16 [B*T, 64*H] = [{rows}, {64 * heads}] view on the op's device "
                         "with unit column stride and a 16-B aligned base and row stride")
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (64 * heads,) \
            or not weight.is_contiguous() or weight.data_ptr() % 16 or weight.device != device:
        raise ValueError(f"gated_norm weight must be a contiguous, 16-B aligned BF16 [{64 * heads}] tensor on the "
                         "op's device")
    e = finite_float(eps)
    if e is None or e < 0.0:
        raise ValueError("gated_norm eps must be a finite float >= 0")
    return (z, weight), e


def norm_tensors(gated_norm):
    """The compile-time tensors of the op's gated_norm (the compile arguments after the stream): (z, weight), or ()
    when off."""
    return () if gated_norm is None else tuple(gated_norm[:2])


def norm_call_args(gated_norm):
    """The trailing launch arguments (norm_z, norm_w) of a compiled fused / GDP / pair function: (z, weight), or
    (None, None) when off. Every launch passes both: a function loaded from the disk cache (compile_kernel) takes every
    parameter of the kernel's __call__, also the ones its compile left at their defaults, so in-process and
    cache-loaded functions get identical calls."""
    return (None, None) if gated_norm is None else tuple(gated_norm[:2])
