# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Persistent compile cache of the PrimsTS attention-score kernels.

Compiled CANDIDATE scorers are written to the FlashInfer JIT
directory (module ``prims_ts_attn_score``, as the Prims-TS MoE GEMMs in
``prims_ts_moe_gemm``) and loaded from there by later processes, so a tuning
pass, a gate or a server start compiles each kernel once per machine. The
module is invalidated as a whole when the attention-score sources (with every
module they import), the CuTe-DSL stack or the compile architecture change; within it a kernel is named
after everything else its code depends on (:func:`_disk_kernel_name`): its
class, its full AttnScoreConfig (tactic and static arch fields included),
its grid size, the compile-time types of its launch arguments, the compile
options and the debug-check setting. Each prepared binding keeps its loaded
launchers, and preparation runs outside CUDA graph capture, so a capture never
reads the disk. Every new binding reloads its stages from this cache.
"""

from __future__ import annotations

from contextlib import ExitStack
from copy import copy
import dataclasses
import functools
import hashlib
import json
import os
from pathlib import Path
import shlex
import struct
import tempfile
from typing import Any, Callable

_DISK_MODULE_NAME = "prims_ts_attn_score"


@dataclasses.dataclass(frozen=True)
class RuntimeDimension:
    """One runtime tensor extent or stride, with a validated divisor."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Every runtime value must divide by this; it becomes the CuTe symbol's divisibility.
    divisor: int = 1

    def check(self, value):
        if value % self.divisor:
            raise ValueError(f"tensor layout must be divisible by {self.divisor}")


@dataclasses.dataclass(frozen=True)
class TensorSignature:
    """Disk identity and CuTe ABI of a tensor with runtime dimensions."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Assumed byte alignment of the tensor's base address.
    alignment: int
    # torch dtype name without the "torch." prefix; selects the CuTe element type.
    dtype: str
    # Extents; a RuntimeDimension is a runtime int32 symbol, an int is compiled in.
    shape: tuple
    # Strides; a RuntimeDimension is a runtime int64 symbol with a checked divisor.
    stride: tuple

    @classmethod
    def bind(cls, tensor, *, axes=(), strides=(), alignment=16):
        shape = list(tensor.shape)
        stride = list(tensor.stride())
        for axis in axes:
            shape[axis] = RuntimeDimension()
        for axis, divisor in strides:
            dimension = RuntimeDimension(divisor)
            dimension.check(stride[axis])
            stride[axis] = dimension
        return cls(
            dtype=str(tensor.dtype).removeprefix("torch."),
            shape=tuple(shape),
            stride=tuple(stride),
            alignment=alignment,
        )

    def argument(self):
        import cutlass
        import cutlass.cute as cute

        dtype = {
            "bfloat16": cutlass.BFloat16,
            "float16": cutlass.Float16,
            "float32": cutlass.Float32,
            "float8_e4m3fn": cutlass.Float8E4M3FN,
            "int8": cutlass.Int8,
            "int32": cutlass.Int32,
            "int64": cutlass.Int64,
            "uint8": cutlass.Uint8,
        }[self.dtype]

        def symbolic(layout, make_dim):
            return tuple(
                make_dim(divisibility=dim.divisor)
                if isinstance(dim, RuntimeDimension)
                else dim
                for dim in layout
            )

        return cute.runtime.make_fake_tensor(
            dtype,
            symbolic(self.shape, cute.sym_int32),
            symbolic(self.stride, cute.sym_int64),
            assumed_align=self.alignment,
        )


def signature_arguments(signature):
    """Lower the same declaration used by the persistent cache into CuTe."""
    import cutlass

    def argument(spec):
        if isinstance(spec, TensorSignature):
            return spec.argument()
        if isinstance(spec, tuple):
            return tuple(argument(item) for item in spec)
        if isinstance(spec, float):
            return cutlass.Float32(spec)
        return None if spec is None else cutlass.Int32(spec)

    return tuple(argument(spec) for spec in signature)


def candidate_signature(kernel, arguments):
    """Bind the scorer's runtime tensor extents and static layout contracts."""
    kernel = copy(kernel)
    kernel.symbolic_layouts = True
    cfg = kernel.cfg
    values, table, counts, lengths, schedule, _, thresholds, scales = arguments[3:11]
    inline_decode = cfg.inline_balanced and cfg.next_n is not None
    if inline_decode:
        min_unit = cfg.stage_unroll * cfg.tile_kv
        max_keys = min(table.shape[1] * cfg.page_size, (1 << 31) - 1)
        max_units = (max_keys + min_unit - 1) // min_unit
        if arguments[12] * max_units > (1 << 31) - 1:
            raise ValueError("inline BALANCE prefix exceeds the Int32 range")
    kernel.single_request_schedule = (
        inline_decode
        and schedule is not None
        and (schedule.ndim == 1 or schedule.ndim == 2 and schedule.shape[1] == 1)
        and schedule.shape[0] == 1
    )
    if cfg.global_pooled and (
        len(values.shape) != 2
        or values.shape[1] < 8
        or counts.shape != (values.shape[0], 2)
        or values.stride(0) % 2
    ):
        raise ValueError("global pooled publication requires headers and paired counts")

    def rows(tensor):
        return TensorSignature.bind(tensor, axes=(0,))

    def workspace(tensor):
        # Contiguous prefill stages into max_chunk_size buffers. The live
        # query and KV bounds arrive separately from these physical extents.
        return (
            TensorSignature.bind(tensor)
            if cfg.contiguous_kv and getattr(kernel, "capacity_staged", True)
            else rows(tensor)
        )

    def metadata(tensor):
        if tensor is None:
            return None
        if isinstance(tensor, float):
            return 1.0
        if isinstance(tensor, tuple):
            return tuple(metadata(item) for item in tensor)
        return workspace(tensor)

    written_schedule = (
        schedule is not None and cfg.schedule_has_sentinel and not cfg.inline_balanced
    )
    scale_layout = (
        None
        if scales is None
        else TensorSignature.bind(
            scales,
            axes=(scales.ndim - 1,),
            strides=((0, 1),) if scales.ndim == 2 else (),
        )
    )
    signature = (
        rows(arguments[0]),
        workspace(arguments[1]),
        metadata(arguments[2]),
        # Arena and page-table row strides are fixed for the deployment.
        workspace(values),
        workspace(table),
        workspace(counts),
        workspace(lengths),
        TensorSignature.bind(schedule) if written_schedule else metadata(schedule),
        metadata(arguments[8]),
        metadata(thresholds),
        scale_layout,
        *arguments[11:],
    )
    return kernel, signature


def metadata_signature(kernel, arguments):
    """Declare runtime METADATA layouts and launch scalars."""
    from .attn_score_decode import (
        BalancedCandidateSchedule,
        DecodeMetadata,
        DecodeMetadataSchedule,
    )

    if not isinstance(
        kernel,
        (DecodeMetadata, BalancedCandidateSchedule, DecodeMetadataSchedule),
    ):
        return kernel, None

    def bind(operand):
        import torch

        if isinstance(operand, tuple):
            return tuple(bind(item) for item in operand)
        return (
            TensorSignature.bind(operand, axes=(0,))
            if isinstance(operand, torch.Tensor)
            else operand
        )

    return kernel, tuple(bind(operand) for operand in arguments)


def ptxas_register_flags(kernel):
    kernel = getattr(kernel, "__self__", kernel)
    cap = getattr(kernel, "ptxas_max_registers", None)
    if getattr(kernel, "ptxas_override_directives", False):
        # PTX launch bounds otherwise take precedence over maxrregcount.
        return f' --ptxas-options="--maxrregcount={cap} --override-directive-values"'
    return f" --ptxas-options=--maxrregcount={cap}" if cap is not None else ""


def _kernel_closure():
    """Import closure of attn_score_kernel.py (_cute_dsl_source, as the strict
    CuTe-DSL cache key builds it, whatever FLASHINFER_CUTE_DSL_STRICT_CACHE_KEY
    says): the device code inlines helpers of the modules it imports (e.g.
    selective_score_f32 and abs_f32 from attn_score_math.py), so their edits
    must invalidate."""
    from flashinfer.jit._cute_dsl_source import _import_closure

    return _import_closure(Path(__file__).resolve().parent / "attn_score_kernel.py")


@functools.cache
def _kernel_source_files() -> tuple[str, ...]:
    """Sources whose content invalidates every persisted scorer: the
    attention-score package, every module the kernel imports (its import
    closure) and the CuTe-DSL bootstrap of Prims-TS. The selective-logits
    wrapper only builds the launch arguments, whose types are part of each
    kernel's name instead."""
    package = Path(__file__).resolve().parent
    from importlib.util import find_spec

    from flashinfer.jit._cute_dsl_source import _import_closure

    sample_closure = _import_closure(
        package / "sample" / "attn_score_sample_max_ctas_kernel.py"
    )
    files = {
        *(Path(f) for f in sample_closure.files),
        *package.glob("*.py"),
        Path(find_spec("flashinfer.prims_ts.cutlass_dsl").origin),
        *(Path(f) for f in _kernel_closure().files),
    }
    return tuple(sorted(str(path) for path in files))


@functools.cache
def _kernel_source_sha256() -> str | None:
    """Hash of :func:`_kernel_source_files` by content, plus the closure's
    package initializers by the bindings the kernel uses (as the strict key
    does, so a new re-export does not invalidate); None when a file cannot be
    read, which disables persistence rather than weakening the key."""
    from flashinfer.jit._cute_dsl_source import (
        _hash_source_files,
        _initializer_digest,
        _source_label,
    )
    from flashinfer.jit.core import logger

    try:
        sha = hashlib.sha256(_hash_source_files(_kernel_source_files()).encode())
        initializers = _kernel_closure().initializers
        for path in sorted(initializers, key=_source_label):
            sha.update(f"{_source_label(path)} (initializer)".encode())
            sha.update(_initializer_digest(Path(path), initializers[path]).encode())
        return sha.hexdigest()
    except (OSError, SyntaxError, ValueError) as exc:
        logger.warning(
            f"Cannot hash the PrimsTS attention-score sources ({exc}); compiled "
            "scorers are not persisted."
        )
        return None


def _disk_kernel_name(
    kernel: Any, args: tuple, options: str, arch: str, *, tensor_specs: tuple = ()
) -> str:
    """Name of a scorer in the persistent module: everything its code
    depends on besides the module-level sources and CuTe-DSL stack."""
    from flashinfer.prims_ts._compile_key import _arg_type_key

    from .attn_score_utils import iket_compiler_opt

    properties = {
        "kernel": type(kernel).__qualname__,
        "cfg": kernel.compile_spec
        if hasattr(kernel, "compile_spec")
        else kernel.cfg.cache_fields(),
        "num_sms": kernel.num_sms,
        # The stream is the last compile argument; scalars contribute
        # their type only (they are dynamic kernel arguments).
        "args": [_arg_type_key(arg) for arg in args[:-1]],
        "options": options,
        "debug_checks": os.environ.get("FLASHINFER_PRIMS_TS_DEBUG_CHECKS"),
        "compiler_opt": iket_compiler_opt(),
    }
    if tensor_specs:
        properties["tensor_specs"] = tensor_specs

    def encode(value):
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return (
                type(value).__module__,
                type(value).__qualname__,
                {
                    field.name: getattr(value, field.name)
                    for field in dataclasses.fields(value)
                    if field.repr
                },
            )
        return str(value)

    identity = json.dumps(properties, sort_keys=True, default=encode)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    # The digest names the kernel uniquely; the variant is a readable prefix,
    # bounded so lock and temporary files stay within a 255-byte basename.
    return f"{kernel.cfg.variant_name[:150]}_{arch}_{digest}"


def _compile_with_cache(
    compile_fn: Callable[[], Any],
    identity: tuple[str, str, str] | None = None,
    *,
    enable_tvm_ffi: bool = True,
) -> Any:
    """Load a cached kernel without locking; compile a miss once under the kernel lock."""
    from flashinfer.jit.cute_dsl_core import (
        _compile_in_process,
        cute_dsl_cache_disabled,
        build_and_load_cute_dsl_kernel,
    )
    from flashinfer.jit.core import MissingJITCacheError

    if identity is None:
        if not cute_dsl_cache_disabled() and os.environ.get("FLASHINFER_DISABLE_JIT"):
            raise MissingJITCacheError(
                "JIT compilation is disabled via FLASHINFER_DISABLE_JIT, "
                "but the required kernel is not found in the JIT cache.",
                spec=None,
            )
        return _compile_in_process(compile_fn)
    module_name, kernel_name, source_sha256 = identity
    return build_and_load_cute_dsl_kernel(
        module_name,
        kernel_name,
        compile_fn,
        enable_tvm_ffi=enable_tvm_ffi,
        source_sha256=source_sha256,
    )


def compile_or_load(
    kernel: Any,
    args: tuple,
    options: str,
    arch: str,
    compile_fn: Callable[[], Any],
    *,
    enable_tvm_ffi: bool = False,
    tensor_specs: tuple = (),
) -> Any:
    """Load or compile a prefill scorer, with separate TVM-FFI and raw modules."""
    from flashinfer.jit.cute_dsl_core import cute_dsl_cache_disabled

    source_sha256 = _kernel_source_sha256()
    if cute_dsl_cache_disabled() or source_sha256 is None:
        return _compile_with_cache(compile_fn)
    identity = (
        _DISK_MODULE_NAME + ("_tvm_ffi" if enable_tvm_ffi else ""),
        _disk_kernel_name(kernel, args, options, arch, tensor_specs=tensor_specs),
        source_sha256,
    )
    return _compile_with_cache(compile_fn, identity, enable_tvm_ffi=enable_tvm_ffi)


@functools.cache
def _decode_source_files() -> tuple[str, ...]:
    from flashinfer.experimental.attn_scores._compile_cache import _source_files

    return tuple(
        sorted(
            {
                str(path)
                for path in (
                    *_kernel_source_files(),
                    *_kernel_closure().initializers,
                    *_source_files(),
                )
            }
        )
    )


@functools.cache
def _decode_source_sha256() -> str | None:
    """Hash the decode stage sources once per process; None bypasses the disk cache."""
    from flashinfer.attention.prims_ts.compile_cache import (
        kernel_source_files as attention_source_files,
    )
    from flashinfer.jit._cute_dsl_source import _hash_source_files
    from flashinfer.jit.core import logger

    try:
        return _hash_source_files((*attention_source_files(), *_decode_source_files()))
    except (OSError, TypeError, SyntaxError, ValueError) as exc:
        logger.warning(
            f"Cannot hash the PrimsTS decode-stage sources ({exc}); compiled "
            "stages are not persisted."
        )
        return None


def _ordered_config(value):
    """Keep decode cache keys independent of dataclass field declaration order."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = sorted(dataclasses.fields(value), key=lambda field: field.name)
        return (
            type(value).__module__,
            type(value).__qualname__,
            tuple(
                (field.name, _ordered_config(getattr(value, field.name)))
                for field in fields
                if field.compare
            ),
        )
    if isinstance(value, (tuple, list)):
        return tuple(_ordered_config(item) for item in value)
    return value


def _decode_compile_spec(kernel: Any, arguments: tuple) -> tuple:
    """Static entry, configuration and tensor layouts without device addresses.

    Scalar arguments are runtime parameters, never compile-time constants.
    Store the scorer configuration and its chosen schedule tactic separately
    from the runtime operand descriptors.
    """
    import torch

    owner = getattr(kernel, "__self__", kernel)
    entry = getattr(getattr(kernel, "__func__", None), "__name__", "__call__")
    config = getattr(owner, "compile_spec", dataclasses.MISSING)
    if config is dataclasses.MISSING and hasattr(owner, "cfg"):
        cfg = owner.cfg
        if getattr(cfg, "uniform_query_weight", None) is False:
            module, name, fields = _ordered_config(cfg)
            cfg = (
                module,
                name,
                tuple(pair for pair in fields if pair[0] != "uniform_query_weight"),
            )
        config = (cfg, owner.num_sms)
        if getattr(owner, "single_request_schedule", False):
            config += ("single_request_schedule",)
    elif config is dataclasses.MISSING:
        config = tuple(sorted(vars(owner).items()))

    def layout(argument):
        if isinstance(argument, TensorSignature):
            return argument
        if isinstance(argument, torch.Tensor):
            return (
                str(argument.dtype),
                tuple(argument.shape),
                tuple(argument.stride()),
                16,
            )
        if isinstance(argument, tuple):
            return tuple(layout(item) for item in argument)
        return type(argument)

    return (
        (type(owner).__module__, type(owner).__qualname__, entry),
        config,
        tuple(layout(argument) for argument in arguments),
    )


def _decode_stage_cache_identity(kernel, arguments, options, arch):
    import torch

    from flashinfer.attention.prims_ts.compile_cache import (
        compile_cache_key as _compile_cache_key,
    )
    from flashinfer.jit.cute_dsl_core import cute_dsl_cache_disabled

    from .attn_score_utils import iket_compiler_opt

    if cute_dsl_cache_disabled():
        return None
    owner = getattr(kernel, "__self__", kernel)
    kind = getattr(owner, "variant_name", None)
    if kind is None:
        kind = owner.cfg.variant_name if hasattr(owner, "cfg") else "stage"
    key = _compile_cache_key(
        _ordered_config(_decode_compile_spec(kernel, arguments)),
        options,
        (
            arch,
            os.environ.get("FLASHINFER_PRIMS_TS_DEBUG_CHECKS"),
            iket_compiler_opt(),
        ),
    )
    if key is None:
        return None

    major, minor = torch.cuda.get_device_capability()
    source_sha256 = _decode_source_sha256()
    if source_sha256 is None:
        return None
    return "prims_ts_decode_scores", f"{kind}_sm{major}{minor}_{key}", source_sha256


def compile_decode_stage(
    kernel: Any,
    arguments: tuple,
    options: str,
    arch: str,
    compile_fn: Callable[[], Any],
) -> Any:
    """Load or compile a paged sampler, scorer or recovery entry."""
    identity = _decode_stage_cache_identity(kernel, arguments, options, arch)
    return _compile_with_cache(compile_fn, identity)


def _cubin_has_no_stack(cubin):
    """Check the global CUDA ELF frame-size records for a cap trial."""
    if cubin[:6] != b"\x7fELF\x02\x01":
        return False
    section_header = struct.Struct("<IIQQQQIIQQ")
    try:
        (machine,) = struct.unpack_from("<H", cubin, 0x12)
        if machine != 190:  # EM_CUDA
            return False
        (section_offset,) = struct.unpack_from("<Q", cubin, 0x28)
        entry_size, count, names_index = struct.unpack_from("<HHH", cubin, 0x3A)
        if entry_size != section_header.size or names_index >= count:
            return False
        table_end = section_offset + count * entry_size
        if table_end > len(cubin):
            return False
        table = memoryview(cubin)[section_offset:table_end]
        names_offset, names_size = section_header.unpack_from(
            table, names_index * entry_size
        )[4:6]
        names = cubin[names_offset : names_offset + names_size]
        for header in section_header.iter_unpack(table):
            name = header[0]
            if names[name : name + 9] == b".nv.info\0":
                offset, size = header[4:6]
                break
        else:
            return False
        end = offset + size
        if end > len(cubin):
            return False
        frame_found = False
        while offset < end:
            fmt, attr, size = struct.unpack_from("<BBH", cubin, offset)
            offset += 4
            if fmt != 4 or offset + size > end:
                return False
            # EIATTR_FRAME_SIZE and EIATTR_MIN_STACK_SIZE are per symbol.
            if attr in (0x11, 0x12):
                if size != 8 or struct.unpack_from("<I", cubin, offset + 4)[0]:
                    return False
                frame_found |= attr == 0x11
            offset += size
        return frame_found
    except struct.error:
        return False


class _ScorerStackFrame(Exception):
    """The capped scorer has, or could not rule out, a stack frame."""


def compile_spill_free_decode_scorer(
    kernel, arguments, options, arch, compile_fn, *, fallback_fn=None
):
    """Keep a capped scorer only when its compiled image has no local frame."""
    import torch
    from flashinfer.jit.cute_dsl_core import JitSpecCuteDsl

    capped = options + ptxas_register_flags(kernel)
    checked = capped + " (checked scorer stack)"
    # Use a distinct cache key for the uncapped result of a rejected cap.
    fallback = checked + " (uncapped)"
    build_fallback = fallback_fn or (lambda: compile_fn(options))
    if torch.cuda.is_initialized():
        identity = _decode_stage_cache_identity(kernel, arguments, fallback, arch)
        if identity is not None:
            module, name, source = identity
            cached = JitSpecCuteDsl(module, name, build_fallback, source).try_load()
            if cached is not None:
                return cached, False

    with ExitStack() as artifacts:

        def build_checked():
            directory = artifacts.enter_context(
                tempfile.TemporaryDirectory(prefix="prims-ts-scorer-")
            )
            scorer = compile_fn(
                f"{capped} --keep-cubin --dump-dir={shlex.quote(directory)}"
            )
            cubins = list(Path(directory).glob("*.cubin"))
            if len(cubins) != 1 or not _cubin_has_no_stack(cubins[0].read_bytes()):
                raise _ScorerStackFrame
            return scorer

        try:
            return (
                compile_decode_stage(kernel, arguments, checked, arch, build_checked),
                True,
            )
        except _ScorerStackFrame:
            pass
    return (
        compile_decode_stage(kernel, arguments, fallback, arch, build_fallback),
        False,
    )
