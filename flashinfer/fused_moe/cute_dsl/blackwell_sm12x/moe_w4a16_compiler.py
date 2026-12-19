"""In-memory and on-disk compile cache for the SM12x W4A16 CuTe-DSL kernels."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

_CUTE_DSL_MODULE = "b12x_moe_w4a16"
_NON_IDENT_RE = re.compile(r"[^A-Za-z0-9_]+")
_SOURCE_DIR = Path(__file__).resolve().parent
_SOURCE_FILES: tuple[str, ...] = tuple(
    str(_SOURCE_DIR / name)
    for name in (
        "moe_activation.py",
        "moe_w4a16_activations.py",
        "moe_w4a16_compiler.py",
        "moe_w4a16_fp4_helpers.py",
        "moe_w4a16_kernel.py",
    )
)


def _json_pod(value: Any, *, path: str = "value") -> Any:
    """Coerce a compile-spec fact into a JSON-stable plain value."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_pod(v, path=f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict):
        return {
            str(k): _json_pod(v, path=f"{path}.{k}") for k, v in sorted(value.items())
        }
    raise TypeError(
        f"compile spec fact {path} of type {type(value).__name__} is not a "
        "JSON-stable plain value"
    )


@dataclass(frozen=True)
class KernelCompileSpec:
    kernel_id: str
    version: int
    json_key: str

    @staticmethod
    def from_facts(kernel_id: str, version: int, *facts: object) -> "KernelCompileSpec":
        json_key = json.dumps(
            [str(kernel_id), int(version), _json_pod(list(facts), path="facts")],
            separators=(",", ":"),
        )
        return KernelCompileSpec(
            kernel_id=str(kernel_id), version=int(version), json_key=json_key
        )

    @staticmethod
    def from_key(
        kernel_id: str,
        version: int,
        key: tuple[object, ...],
        *,
        labels: tuple[str, ...] | None = None,
    ) -> "KernelCompileSpec":
        if labels is not None and len(labels) != len(key):
            raise ValueError(
                f"compile spec labels length {len(labels)} does not match "
                f"key length {len(key)}"
            )
        facts: tuple[object, ...]
        if labels is not None:
            facts = tuple((str(labels[idx]), value) for idx, value in enumerate(key))
        else:
            facts = tuple(key)
        return KernelCompileSpec.from_facts(kernel_id, version, *facts)


def _compile_options_str(dsl_compile_options: Any) -> str:
    """Build the CuTe-DSL option string with TVM-FFI enabled for disk export."""
    if dsl_compile_options is None:
        return "--opt-level 2 --enable-tvm-ffi"
    if isinstance(dsl_compile_options, str):
        if "--enable-tvm-ffi" in dsl_compile_options:
            return dsl_compile_options
        return f"{dsl_compile_options} --enable-tvm-ffi".strip()
    opt_value = getattr(dsl_compile_options, "_value", None)
    if opt_value is not None:
        return f"--opt-level {int(opt_value)} --enable-tvm-ffi"
    raise TypeError(
        f"unsupported dsl_compile_options type: {type(dsl_compile_options).__name__}"
    )


def disk_kernel_name(compile_spec: KernelCompileSpec, options_str: str) -> str:
    """Deterministic, symbol-safe on-disk artifact name injective over spec + options."""
    safe_id = _NON_IDENT_RE.sub("_", compile_spec.kernel_id).strip("_") or "kernel"
    payload = f"{compile_spec.json_key}\0{options_str}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return f"{safe_id}_v{compile_spec.version}_{digest}"


_COMPILE_CACHE: dict[tuple[str, str], Any] = {}
_COMPILE_CACHE_LOCK = RLock()


def compile(
    func: Any,
    *args: Any,
    compile_spec: KernelCompileSpec | None = None,
    dsl_compile_options: Any = None,
    **kwargs: Any,
) -> Any:
    """Compile a W4A16 CuTe-DSL kernel with in-memory and persistent on-disk caching."""
    import cutlass.cute as cute

    from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel

    if compile_spec is None:
        raise ValueError("compile() requires a compile_spec")
    options_str = _compile_options_str(dsl_compile_options)
    cache_key = (compile_spec.json_key, options_str)
    with _COMPILE_CACHE_LOCK:
        compiled = _COMPILE_CACHE.get(cache_key)
    if compiled is not None:
        return compiled

    compiled = build_and_load_cute_dsl_kernel(
        _CUTE_DSL_MODULE,
        disk_kernel_name(compile_spec, options_str),
        lambda: cute.compile(func, *args, options=options_str, **kwargs),
        extra_key_files=_SOURCE_FILES,
    )
    with _COMPILE_CACHE_LOCK:
        _COMPILE_CACHE[cache_key] = compiled
    return compiled


def clear_compile_cache() -> None:
    with _COMPILE_CACHE_LOCK:
        _COMPILE_CACHE.clear()
