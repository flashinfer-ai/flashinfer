"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import functools
import hashlib
import json
import os
import re
import shutil
import sys
import sysconfig
from copy import copy
from pathlib import Path
from threading import get_ident, RLock
from typing import Any, Callable, Optional, Sequence, TextIO

from filelock import FileLock

from . import env as jit_env
from ._cuda_architecture import cute_dsl_providers_for
from .core import JitSpec, MissingJITCacheError, get_tmpdir, logger
from ._cute_dsl_source import (
    _hash_source_files,
    cute_dsl_strict_cache_key as cute_dsl_strict_cache_key,
)

_META_FILENAME = "meta.json"
_WORKER_TARGET_ARCH_ENV = "_FLASHINFER_CUTE_DSL_WORKER_TARGET_ARCH"

# Code generation fields on older CuTe DSL releases that predate cache_key_str.
_LEGACY_COMPILE_ENVIRONMENT_FIELDS = (
    "arch",
    "compiler_opt",
    "debug",
    "dryrun",
    "enable_assertions",
    "enable_tvm_ffi",
    "lineinfo",
    "loc_tracebacks",
    "shared_libs",
    "warnings_as_errors",
    # Present in CuTe DSL 4.7, but absent in older wheels.
    "tolerate_m2m",
)


# CuTe DSL compiler options are process-global, even for distinct kernels.
_compile_lock = RLock()
_compile_environment_lock = RLock()
_active_compile_environment: Optional[tuple[int, str]] = None


def _reset_compile_lock() -> None:
    global _compile_lock, _compile_environment_lock, _active_compile_environment
    _compile_lock = RLock()
    _compile_environment_lock = RLock()
    _active_compile_environment = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_compile_lock)


def _compile_in_process(
    compile_fn: Callable[[], Any], *, expected_environment: Optional[str] = None
) -> Any:
    global _active_compile_environment
    with _compile_lock:
        with _compile_environment_lock:
            previous = _active_compile_environment
            if (
                expected_environment is not None
                or "cutlass.cutlass_dsl.cutlass" in sys.modules
            ):
                key = _read_cute_dsl_compile_environment_key()
                _check_compile_environment(expected_environment, key)
                _active_compile_environment = previous or (get_ident(), key)
        try:
            result = compile_fn()
            if expected_environment is not None:
                with _compile_environment_lock:
                    _check_compile_environment(
                        expected_environment, _read_cute_dsl_compile_environment_key()
                    )
            return result
        finally:
            with _compile_environment_lock:
                _active_compile_environment = previous


def _get_cute_dsl_compile_environment_key() -> str:
    # Compiler contexts can temporarily modify the live DSL environments.
    # A concurrent lookup can use the settings captured before compilation.
    # A nested lookup on the compiler thread must see that thread's settings.
    with _compile_environment_lock:
        active = _active_compile_environment
        if active is not None and active[0] != get_ident():
            return active[1]
        return _read_cute_dsl_compile_environment_key()


def _check_compile_environment(expected: Optional[str], actual: str) -> None:
    if expected is not None and expected != actual:
        raise RuntimeError(
            "CuTe-DSL compiler settings changed after the cache key was captured. "
            "Create a new JitSpecCuteDsl for the current settings."
        )


@functools.lru_cache(maxsize=32)
def _portable_shared_libs(cutlass_file: str, shared_libs: str) -> str:
    # Wheel contents are fixed for this process. Avoid resolving these paths on
    # every cache lookup, and keep the CUDA variant and external paths in the key.
    wheel_root = Path(cutlass_file).resolve().parents[2]
    if wheel_root.name != "nvidia_cutlass_dsl":
        return shared_libs
    portable = []
    for library in shared_libs.split(os.pathsep):
        path = Path(library)
        if path.is_absolute():
            resolved = path.resolve()
            if resolved.is_relative_to(wheel_root):
                library = (
                    f"<cutlass-wheel>/{resolved.relative_to(wheel_root).as_posix()}"
                )
        portable.append(library)
    return os.pathsep.join(portable)


def _read_cute_dsl_compile_environment_key() -> str:
    import cutlass
    from cutlass.cutlass_dsl.cutlass import CuTeDSL, CuteExperimentalDSL

    # A compilation can trace helpers from either DSL.
    environments = []
    for dsl_class in (CuTeDSL, CuteExperimentalDSL):
        dsl = dsl_class._get_dsl()
        environment = dsl.envar
        if environment.shared_libs:
            libraries = _portable_shared_libs(cutlass.__file__, environment.shared_libs)
            if libraries != environment.shared_libs:
                # Resolve lazy device detection on the singleton before copying.
                _ = environment.arch
                environment = copy(environment)
                environment.shared_libs = libraries
        cache_key = getattr(environment, "cache_key_str", None)
        if cache_key is not None:
            environments.append(cache_key())
            continue
        legacy_key = {
            name: value
            for name in _LEGACY_COMPILE_ENVIRONMENT_FIELDS
            if (value := getattr(environment, name, None)) is not None
        }
        mode = getattr(dsl, "_preprocess_mode", None)
        if mode is not None:
            # CuTe DSL 4.7's mode key ends with a process-local epoch.
            # Only the two frontend flags and preprocessor type affect codegen.
            legacy_key["preprocess_mode"] = mode.current_mode_key()[:3]
        environments.append(legacy_key)
    return hashlib.sha256(json.dumps(environments).encode()).hexdigest()


_cache_not_writable_logged = False


def _warn_cache_not_writable(error: OSError) -> None:
    global _cache_not_writable_logged
    if not _cache_not_writable_logged:
        _cache_not_writable_logged = True
        logger.warning(
            f"CuTe-DSL disk cache is not writable ({error}); compiling kernels "
            "in process without caching them."
        )


def cute_dsl_cache_disabled() -> bool:
    """Whether the CuTe-DSL disk cache is disabled via environment variable."""
    return os.environ.get("FLASHINFER_CUTE_DSL_DISABLE_CACHE", "0") == "1"


def _autotune_wheel_provenance(dist, record, direct_url):
    """Ignore install locations when sharing tactic choices, never executable code."""
    import csv
    import io

    original = record, direct_url
    if not record or ".dist-info/WHEEL," not in record:
        return original
    try:
        if direct_url is not None:
            # A local wheel can have an empty archive_info. Its RECORD still
            # fingerprints the installed payload. Keep VCS and source installs exact.
            source = json.loads(direct_url)
            if (
                not isinstance(source, dict)
                or not isinstance(source.get("archive_info"), dict)
                or not isinstance(source.get("url"), str)
                or not source["url"].startswith("file:///")
                or not source["url"].endswith(".whl")
                or "vcs_info" in source
                or "dir_info" in source
            ):
                return original
            source["url"] = source["url"].rsplit("/", 1)[-1]
            direct_url = json.dumps(source, sort_keys=True)

        rows = list(csv.reader(io.StringIO(record), strict=True))
        if any(len(row) != 3 or not row[0] for row in rows):
            return original
        wheels = [p for p, h, _ in rows if p.endswith(".dist-info/WHEEL") and h]
        if len(wheels) != 1 or "/" in wheels[0].removesuffix("/WHEEL"):
            return original
        info = wheels[0].removesuffix("WHEEL")
        if [info + "RECORD", "", ""] not in rows or len({r[0] for r in rows}) != len(
            rows
        ):
            return original
        scripts = {
            f"../../../bin/{ep.name}"
            for ep in dist.entry_points
            if ep.group == "console_scripts"
        }
        changed = has_payload = False
        for row in rows:
            path, digest, size = row
            if (
                not digest
                and not size
                and (path == info + "RECORD" or path.endswith(".pyc"))
            ):
                continue
            if not size.isdecimal() or not re.fullmatch(
                r"sha256=[a-zA-Z0-9_-]{43}", digest
            ):
                return original
            if not path.startswith((info, "../", "/")):
                has_payload = True
            if path in scripts:
                # Generated console scripts embed the install prefix in their shebang.
                head, sep, body = dist.locate_file(path).read_bytes().partition(b"\n")
                interp = (
                    re.fullmatch(
                        rb"/(?:[^\s/]+/)*(?P<exe>python(?:3(?:\.\d+)*)?)"
                        rb"(?P<args>[ \t]+.*)?",
                        head[2:],
                    )
                    if sep and head.startswith(b"#!/")
                    else None
                )
                normalized = None
                if interp:
                    normalized = (
                        b"#!"
                        + interp.group("exe")
                        + (interp.group("args") or b"")
                        + b"\n"
                        + body
                    )
                elif sep and head == b"#!/bin/sh":
                    # distlib writes a shell launcher when the interpreter path
                    # has spaces or exceeds the shebang length limit:
                    #   #!/bin/sh
                    #   '''exec' "<prefix>/bin/python3.11" <args> "$0" "$@"
                    #   ' '''
                    # Normalize it like the plain form above; keep unknown forms.
                    lines = body.split(b"\n", 2)
                    exec_args = (
                        lines[0][len(b"'''exec' ") : -len(b' "$0" "$@"')]
                        if len(lines) == 3
                        and lines[1] == b"' '''"
                        and lines[0].startswith(b"'''exec' ")
                        and lines[0].endswith(b' "$0" "$@"')
                        else None
                    )
                    # In the quoted branch, characters that are literal inside
                    # double quotes (including shell operators and parentheses)
                    # are part of a plain path; keep the ones the shell still
                    # interprets (" \ $ ` newline) and the unquoted branch's
                    # metacharacters out so those forms stay in the raw record.
                    wrapper = (
                        re.fullmatch(
                            rb'"/'
                            rb'(?:[^"\r\n/\\$`]+/)*'
                            rb'(?P<qexe>python(?:3(?:\.\d+)*)?)"'
                            rb"(?P<qargs>[ \t][A-Za-z0-9_.,:=+/@%-]*)?"
                            rb"|/"
                            rb"(?:[^\s/\"'\\$`;&|<>()#*?~{}\[\]!]+/)*"
                            rb"(?P<exe>python(?:3(?:\.\d+)*)?)"
                            rb"(?P<args>[ \t][A-Za-z0-9_.,:=+/@%-]*)?",
                            exec_args,
                        )
                        if exec_args is not None
                        else None
                    )
                    if wrapper:
                        normalized = (
                            b"#!"
                            + (wrapper.group("qexe") or wrapper.group("exe"))
                            + (wrapper.group("qargs") or wrapper.group("args") or b"")
                            + b"\n"
                            + lines[2]
                        )
                if normalized is not None:
                    row[1:] = [
                        hashlib.sha256(normalized).hexdigest(),
                        str(len(normalized)),
                    ]
                    changed = True
            elif direct_url is not None and path == info + "direct_url.json":
                row[1:] = ["", ""]  # The normalized URL is hashed separately.
                changed = True
            elif direct_url is not None and path == info + "uv_cache.json":
                uv = json.loads(dist.read_text("uv_cache.json"))
                if isinstance(uv, dict) and "timestamp" in uv:
                    del uv["timestamp"]
                    row[1:] = [json.dumps(uv, sort_keys=True), ""]
                    changed = True
        return (rows, direct_url) if changed and has_payload else original
    except (AttributeError, OSError, ValueError, TypeError, csv.Error):
        return original


@functools.cache
def _get_cute_dsl_version(*, for_autotune: bool = False) -> str:
    """Fingerprint of the CuTe-DSL compiler stack.

    Covers TVM-FFI, Torch, Python's ABI, and every installed
    ``nvidia-cutlass-dsl*`` distribution, not just the
    main package: the codegen backend lives in the libs packages, and the
    CUDA-family variant is encoded in the package *name* (e.g.
    ``nvidia-cutlass-dsl-libs-cu13``), so two environments with the same DSL
    version but different libs variants must not share artifacts. The system
    CUDA toolkit does not participate: ``cute.compile`` uses the bundled stack,
    not ``CUDA_HOME``. The active backend is not fingerprinted separately: with
    multiple CUDA-family variants installed, a host driver change can switch
    the selected backend without changing this fingerprint. Persistent caches
    need a reset after such a switch.
    """
    import importlib.metadata

    stack = []
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").lower().replace("_", "-")
        if name in {"torch", "apache-tvm-ffi"} or name.startswith("nvidia-cutlass-dsl"):
            # RECORD distinguishes rebuilt wheels with the same version;
            # direct_url carries the commit of a VCS dependency override.
            record = dist.read_text("RECORD")
            direct_url = dist.read_text("direct_url.json")
            if for_autotune:
                record, direct_url = _autotune_wheel_provenance(
                    dist, record, direct_url
                )
            provenance = json.dumps([record, direct_url]).encode()
            stack.append(
                f"{name}=={dist.version}:{hashlib.sha256(provenance).hexdigest()}"
            )
    return ";".join(
        [
            str(sys.implementation.cache_tag),
            str(sysconfig.get_config_var("SOABI")),
            *sorted(stack),
        ]
    )


@functools.cache
def _get_cute_dsl_provider_version() -> str:
    """Compiler fingerprint that a jit-cache provider object must match.

    Exported objects are host code linked against the CuTe-DSL runtime and the
    TVM-FFI C ABI; Torch and the Python ABI only matter at call time, and
    wheel RECORD hashes differ between otherwise identical installs. So a
    provider is matched on distribution names and versions only, which keeps
    one provider wheel usable across Torch builds and Python versions.
    """
    import importlib.metadata

    stack = set()
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").lower().replace("_", "-")
        if name == "apache-tvm-ffi" or name.startswith("nvidia-cutlass-dsl"):
            stack.add(f"{name}=={dist.version}")
    return ";".join(sorted(stack))


@functools.cache
def _read_provider_meta(meta_path: Path) -> Any:
    # Provider files are immutable for the life of the process.
    return _read_meta(meta_path)


def _get_compile_arch() -> str:
    """The CuTe-DSL compilation target, e.g. ``sm100a``.

    GPU-less workers inherit the caller's module target. Other processes use
    ``CUTE_DSL_ARCH`` when set and the current CUDA device otherwise.
    """
    arch = os.environ.get(_WORKER_TARGET_ARCH_ENV) or os.environ.get("CUTE_DSL_ARCH")
    if not arch:
        import torch

        major, minor = torch.cuda.get_device_capability()
        suffix = "a" if major >= 9 else ""
        arch = f"sm_{major}{minor}{suffix}"
    return sanitize_symbol_name(arch.replace("_", ""))


def _require_cute_dsl_compile_target(environment: Any, options: str = "") -> None:
    """Reject a build whose GPU code cannot execute on the cache target."""
    from cutlass.base_dsl import Arch

    from cutlass.base_dsl.compiler import (
        GPUArch,
        _parse_compile_options_from_str,
    )

    target = _get_compile_arch().replace("sm", "sm_", 1)
    compile_options = _parse_compile_options_from_str(options)
    if environment.compiler_opt:
        compile_options._apply_opt_string(environment.compiler_opt)
    runtime_arch = environment.arch
    compiled_arch = compile_options.options[GPUArch].value or runtime_arch

    def can_run(device: str) -> bool:
        if device == compiled_arch:
            return True
        compatible = getattr(Arch.from_string(device), "can_run_binary_built_for", None)
        return compatible is not None and compatible(Arch.from_string(compiled_arch))

    if not can_run(target) or not can_run(runtime_arch):
        raise ValueError(
            f"CuTe DSL compiler target {compiled_arch} cannot be used with the "
            f"cache target {target} and DSL runtime target {runtime_arch}. "
            "Restrict CUDA_VISIBLE_DEVICES to matching GPUs or configure both "
            "CuTe DSL architecture variables before importing CuTe."
        )


def sanitize_symbol_name(name: str) -> str:
    """Sanitize a name into a valid C symbol / filename component."""
    return re.sub(r"[^0-9a-zA-Z_]", "_", name)


class JitSpecCuteDsl(JitSpec):
    """JitSpec for one CuTe-DSL kernel specialization.

    One instance represents a single compiled kernel (nvcc specs represent a
    whole module); instances of the same op family share a module directory
    and its module-level ``meta.json``.

    ``enable_tvm_ffi`` states how ``compile_fn`` compiles: True for a
    ``cute.compile(..., options="--enable-tvm-ffi")`` kernel, exported and
    reloaded as a TVM-FFI function; False for a kernel compiled without it,
    exported as a plain object file and reloaded as a CuTe-DSL compiled
    function that takes the same arguments as the in-process one.

    ``export_compile_fn``, when given, compiles the same kernel without the
    DSL's execution engine (``cute.compile(..., no_jit_engine=True)``). The
    disk-cache path exports the compiled object and reloads it, so the
    engine, its entry lookup and the TVM-FFI link of the in-process kernel
    are work it never uses; the exported object is the same. ``compile_fn``
    still runs when the cache is disabled or when an export fails and an
    in-process fallback is allowed.

    ``require_persistent`` rejects in-process fallbacks for callers seeding
    the disk cache. A successful load must come from a provider or on-disk
    cache object.
    ``allow_in_process_on_reload_error`` lets a caller reuse a runnable kernel
    from the current build if the exported object cannot be loaded.
    """

    toolchain = "cute_dsl"

    def __init__(
        self,
        module_name: str,
        kernel_name: str,
        compile_fn: Callable[[], Any],
        source_sha256: str,
        *,
        enable_tvm_ffi: bool = True,
        export_compile_fn: Optional[Callable[[], Any]] = None,
        require_persistent: bool = False,
        allow_in_process_on_reload_error: bool = False,
    ):
        self.module_name = module_name
        self.kernel_name = sanitize_symbol_name(kernel_name)
        self.compile_fn = compile_fn
        self.export_compile_fn = export_compile_fn
        self.enable_tvm_ffi = enable_tvm_ffi
        self._require_persistent = require_persistent
        self._allow_in_process_on_reload_error = allow_in_process_on_reload_error
        arch = _get_compile_arch()
        compile_environment = _get_cute_dsl_compile_environment_key()
        self._compile_environment = compile_environment
        # Separate environments can coexist without invalidating each
        # other's module-wide metadata and objects.
        self.module_dir_name = sanitize_symbol_name(
            f"{module_name}_{compile_environment}_{arch}_cute_dsl"
        )
        self.name = f"{self.module_dir_name}/{self.kernel_name}"
        self.module_dir = jit_env.FLASHINFER_JIT_DIR / self.module_dir_name
        self.object_path = self.module_dir / f"{self.kernel_name}.o"
        self.symbol = f"{module_name}_{self.kernel_name}"
        self.expected_meta: dict[str, Any] = {
            "arch": arch,
            "cute_dsl_version": _get_cute_dsl_version(),
            "source_sha256": source_sha256,
            "cute_dsl_compile_environment": compile_environment,
        }
        if not enable_tvm_ffi:
            # The two export formats must never share a module directory.
            self.expected_meta["tvm_ffi"] = False
        self.provider_meta = {
            key: value
            for key, value in self.expected_meta.items()
            if key != "cute_dsl_version"
        }
        self.provider_meta["cute_dsl_provider_version"] = (
            _get_cute_dsl_provider_version()
        )
        # The provider object this spec loaded, if any.
        self._provider_object_path: Optional[Path] = None
        # Retained by build() as a fallback when the artifact cannot be loaded
        # from the disk cache because persistence failed or it was invalidated.
        self._compiled_kernel: Optional[Any] = None
        self._exported_without_engine = False
        # Set when build() could not export: whatever object is on disk is
        # not this build's and may be the unloadable one that caused the miss.
        self._export_failed = False

    @property
    def lock_path(self) -> Path:
        # Keep locks outside module_dir: it can be replaced on invalidation,
        # and creating it before meta.json would make it appear stale.
        # Hash the full identity so long specialization names fit in one filename.
        digest = hashlib.sha256(self.name.encode()).hexdigest()
        return get_tmpdir() / f"cute_dsl_kernel_{digest}.lock"

    @property
    def module_lock_path(self) -> Path:
        # Module metadata and exports are shared by kernels of one op family.
        return get_tmpdir() / f"{self.module_dir_name}.lock"

    @property
    def meta_path(self) -> Path:
        return self.module_dir / _META_FILENAME

    def _same_cache_generation(self, marker: TextIO) -> Optional[bool]:
        """False if the marker was replaced or removed, None if it cannot be checked."""
        try:
            return os.path.samestat(os.fstat(marker.fileno()), self.meta_path.stat())
        except (FileNotFoundError, NotADirectoryError):
            return False
        except OSError:
            return None

    def _cached_entry(self, *, load: bool) -> Any:
        # meta.json is the generation's commit marker, published after the
        # object. Keep its inode alive across the lookup to detect replacement
        # without writing a lock file on cache hits.
        try:
            marker = self.meta_path.open()
        except OSError:
            return None
        with marker:
            try:
                if (
                    json.load(marker) != self.expected_meta
                    or not self.object_path.is_file()
                ):
                    return None
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                return None

            try:
                value = self._load_from_disk() if load else True
            except Exception:
                # A sibling can invalidate the object after the existence check.
                # Preserve genuine loader errors for the same (or unknown) generation.
                if self._same_cache_generation(marker) is False:
                    return None
                raise
            return value if self._same_cache_generation(marker) else None

    def _provider_object_paths(self) -> list[Path]:
        """Matching objects in installed jit-cache providers, best first.

        Providers are read-only: locks, invalidation and exports stay in the
        mutable JIT directory, and a provider miss falls through to it.
        """
        paths = []
        arch = self.expected_meta["arch"]
        carriers = cute_dsl_providers_for(arch)
        for provider in jit_env.FLASHINFER_AOT_PROVIDERS:
            if (
                not carriers & provider.cuda_architectures
                or self.module_dir_name not in provider.modules
            ):
                continue
            module_dir = provider.jit_cache_dir / self.module_dir_name
            path = module_dir / self.object_path.name
            if (
                _read_provider_meta(module_dir / _META_FILENAME) == self.provider_meta
                and path.is_file()
            ):
                paths.append(path)
        return paths

    @property
    def is_compiled(self) -> bool:
        self._verify_compile_environment()
        return bool(self._provider_object_paths()) or (
            self._cached_entry(load=False) is True
        )

    def get_library_path(self) -> Path:
        if self._provider_object_path is not None:
            return self._provider_object_path
        paths = self._provider_object_paths()
        return paths[0] if paths else self.object_path

    def _build_and_load_without_lock(self, error: OSError) -> Any:
        if self._require_persistent:
            raise self._persistent_load_error() from error
        _warn_cache_not_writable(error)
        return self._compile(self.compile_fn)

    def _persistent_load_error(self) -> RuntimeError:
        return RuntimeError(
            f"No loadable persistent CuTe-DSL object at {self.object_path}"
        )

    def _verify_compile_environment(self) -> None:
        _check_compile_environment(
            self._compile_environment, _get_cute_dsl_compile_environment_key()
        )

    def _compile(self, compile_fn: Callable[[], Any]) -> Any:
        return _compile_in_process(
            compile_fn, expected_environment=self._compile_environment
        )

    def try_load(self) -> Optional[Any]:
        """A provider object, else the cached kernel iff its object and
        metadata belong to the same generation."""
        self._verify_compile_environment()
        for path in self._provider_object_paths():
            try:
                kernel = self._load_object(path)
            except Exception as e:  # noqa: BLE001 -- fall back to the JIT cache
                logger.warning(f"Failed to load CuTe-DSL provider object {path}: {e}.")
                continue
            self._provider_object_path = path
            logger.debug(f"Loaded CuTe-DSL kernel {self.name} from provider {path}")
            return kernel
        try:
            return self._cached_entry(load=True)
        except Exception as e:
            logger.warning(
                f"Failed to load cached CuTe-DSL kernel {self.object_path}: {e}. Recompiling."
            )
            return None

    def build(self) -> None:
        """Compile via ``cute.compile`` and export the ``.o`` artifact.

        The caller holds the kernel lock. Compilation does not take the module
        lock; only invalidation and export serialize with sibling kernels.
        By default, a persistence failure keeps the in-process kernel for
        load(). With require_persistent, an export failure raises.
        Stale modules (dsl version / source change) are wiped like a ninja rebuild.
        """
        logger.info(f"Compiling CuTe-DSL kernel {self.name}")
        self._exported_without_engine = False
        self._export_failed = False
        self._compiled_kernel = self._compile(self.export_compile_fn or self.compile_fn)
        exported = False
        try:
            module_lock = FileLock(self.module_lock_path, thread_local=False)
            module_lock.acquire()
        except OSError as e:
            _warn_cache_not_writable(e)
        else:
            try:
                if (
                    self.module_dir.exists()
                    and _read_meta(self.meta_path) != self.expected_meta
                ):
                    logger.info(
                        f"Invalidating stale CuTe-DSL module {self.module_dir_name}"
                    )
                    # Retire the generation before removing any of its objects.
                    self.meta_path.unlink(missing_ok=True)
                    shutil.rmtree(self.module_dir)
                self._export()
                exported = True
            except Exception as e:  # noqa: BLE001 -- persistence is best-effort
                logger.warning(
                    f"Failed to persist CuTe-DSL kernel {self.name} to "
                    f"{self.object_path}: {e}. The kernel will be recompiled next run."
                )
            finally:
                module_lock.release()
        self._export_failed = not exported
        if not exported and self._require_persistent:
            raise self._persistent_load_error()

        if self.export_compile_fn is not None:
            self._exported_without_engine = exported
            # An engine-less kernel can only run after a successful export and reload.
            self._compiled_kernel = None if exported else self._compile(self.compile_fn)

    def compile_and_persist(self, *, force: bool = True) -> None:
        """Build and publish the artifact. Meant for parallel precompilation workers.

        The default forces a rebuild. With force=False, workers filling a cache
        share a published specialization, including one built while waiting.
        Persistence is best-effort unless require_persistent is set.
        """
        if not force and self.is_compiled:
            return
        with FileLock(self.lock_path, thread_local=False):
            if not force and self.is_compiled:
                return
            self._timed_build()

    def load(self) -> Any:
        """The kernel to hand back: the exported artifact whenever one exists.

        The artifact is preferred even immediately after ``build()``.
        ``cute.compile`` does not reject a ``--gpu-arch`` the current device
        cannot run: it returns a callable with no execution engine, which
        compiles cleanly and then raises ``DSLRuntimeError`` on first
        invocation (measured on sm_100a for sm_90a, sm_103a, sm_120a and
        sm_80).  Reloading through ``load_module`` instead either yields a
        properly loaded module or fails here, at build time, rather than
        deferring the failure to the first call in a user's hot path.

        This also removes a divergence: a cache *hit* already returned the
        reloaded artifact, so every second run was exercising that form
        anyway.  Miss and hit now hand back the same thing.

        When persistence is optional, fall back to the in-process object if
        no valid artifact exists. A caller can also opt in to using a runnable
        in-process kernel after a reload error. After a failed export, skip the
        disk lookup because any object there belongs to an earlier build.
        """
        self._verify_compile_environment()
        if not self._export_failed:
            try:
                kernel = self._cached_entry(load=True)
            except Exception as error:
                compiled = self._compiled_kernel
                if (
                    self._require_persistent
                    or not self._allow_in_process_on_reload_error
                    or not callable(compiled)
                    or getattr(compiled, "capi_func", None) is None
                ):
                    raise
                logger.warning(
                    f"Failed to reload CuTe-DSL kernel {self.object_path}: {error}. "
                    "Using the in-process kernel."
                )
                return compiled
            else:
                if kernel is not None:
                    return kernel
        if self._require_persistent:
            raise self._persistent_load_error()
        if self._compiled_kernel is None and self._exported_without_engine:
            if os.environ.get("FLASHINFER_DISABLE_JIT"):
                raise MissingJITCacheError(
                    f"JIT compilation is disabled and the export for {self.name} was invalidated",
                    spec=self,
                )
            self._compiled_kernel = self._compile(self.compile_fn)
            self._exported_without_engine = False
        if self._compiled_kernel is not None:
            return self._compiled_kernel
        raise RuntimeError(f"No valid cached CuTe-DSL kernel for {self.name}")

    def _load_from_disk(self) -> Any:
        return self._load_object(self.object_path)

    def _load_object(self, path: Path) -> Any:
        import cutlass.cute as cute

        module = cute.runtime.load_module(str(path), enable_tvm_ffi=self.enable_tvm_ffi)
        return getattr(module, self.symbol)

    def _export_object(self, object_path: Path) -> None:
        """Write the compiled kernel's object file to ``object_path``."""
        if self.enable_tvm_ffi:
            self._compiled_kernel.export_to_c(
                str(object_path), function_name=self.symbol
            )
            return
        # Without TVM-FFI only the object file is written: export_to_c would
        # also generate a C header, which needs every argument annotated.
        object_path.write_bytes(self._compiled_kernel.dump_to_object(self.symbol))

    def _export(self) -> None:
        self.module_dir.mkdir(parents=True, exist_ok=True)
        tmp_object_path = self.object_path.with_suffix(f".o.tmp.{os.getpid()}")
        tmp_meta_path = self.meta_path.with_suffix(f".json.tmp.{os.getpid()}")
        try:
            self._export_object(tmp_object_path)
            os.replace(tmp_object_path, self.object_path)
            # meta.json is the module's commit marker: written after the
            # object file is in place so a crash never leaves a loadable
            # partial entry. Kernels added to an already-committed module
            # skip the rewrite.
            if _read_meta(self.meta_path) != self.expected_meta:
                with open(tmp_meta_path, "w") as f:
                    json.dump(self.expected_meta, f, indent=2)
                os.replace(tmp_meta_path, self.meta_path)
            logger.info(f"Persisted CuTe-DSL kernel to {self.object_path}")
        finally:
            for tmp in (tmp_object_path, tmp_meta_path):
                if tmp.exists():
                    tmp.unlink()


def _read_meta(meta_path: Path) -> Any:
    try:
        with open(meta_path) as f:
            return json.load(f)
    except Exception:
        return None


def build_and_load_cute_dsl_kernel(
    module_name: str,
    kernel_name: str,
    compile_fn: Callable[[], Any],
    extra_key_files: Sequence[str] = (),
    *,
    enable_tvm_ffi: bool = True,
    export_compile_fn: Optional[Callable[[], Any]] = None,
    source_sha256: Optional[str] = None,
) -> Any:
    """Compile a CuTe-DSL kernel with a persistent on-disk cache.

    Convenience wrapper constructing a :class:`JitSpecCuteDsl` and running
    its ``build_and_load()``. On a cache hit the kernel is reloaded from the
    exported object file without recompilation; on a miss ``compile_fn``
    runs, and the result is stored in the on-disk module directory. If the
    cache locks cannot be taken (read-only ``FLASHINFER_JIT_DIR``), the
    kernel is compiled in process and not cached.

    Parameters
    ----------
    module_name : str
        Op-family name (e.g. ``"nvfp4_quantize"``) for the on-disk module.
    kernel_name : str
        Specialization name of the kernel.
    compile_fn : Callable[[], Any]
        Zero-argument closure performing the ``cute.compile`` call, with
        ``options="--enable-tvm-ffi"`` unless ``enable_tvm_ffi`` is False.
    extra_key_files : Sequence[str]
        Source files whose content participates in cache invalidation.
        Shared by all kernels of the module; a change wipes and lazily
        rebuilds the whole module directory.
    enable_tvm_ffi : bool
        Whether ``compile_fn`` compiles with TVM-FFI (see
        :class:`JitSpecCuteDsl`).
    export_compile_fn : Optional[Callable[[], Any]]
        ``compile_fn`` without the DSL's execution engine, for the exported
        object (see :class:`JitSpecCuteDsl`).
    source_sha256 : Optional[str]
        The hash of ``extra_key_files`` when the caller keeps it across the
        kernels of a module (``_hash_source_files(extra_key_files)``);
        computed here when None.

    Returns
    -------
    A callable taking the same positional arguments as the compiled kernel:
    a TVM-FFI function, or with ``enable_tvm_ffi=False`` a CuTe-DSL compiled
    function.
    """
    if cute_dsl_cache_disabled():
        return _compile_in_process(compile_fn)

    # If any key source is unreadable (missing file, __file__ unavailable
    # under exotic packaging), bypass the disk cache rather than skipping the
    # file from the hash: a weakened key could serve stale artifacts.
    if source_sha256 is None:
        try:
            source_sha256 = _hash_source_files(tuple(extra_key_files))
        except (OSError, TypeError, SyntaxError, ValueError) as e:
            logger.warning(
                f"Cannot hash CuTe-DSL kernel sources for {module_name}/{kernel_name} "
                f"({e}); bypassing the disk cache for this kernel."
            )
            return _compile_in_process(compile_fn)

    spec = JitSpecCuteDsl(
        module_name,
        kernel_name,
        compile_fn,
        source_sha256,
        enable_tvm_ffi=enable_tvm_ffi,
        export_compile_fn=export_compile_fn,
    )
    return spec.build_and_load()
