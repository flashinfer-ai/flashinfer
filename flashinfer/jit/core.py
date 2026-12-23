import abc
import dataclasses
import functools
import json
import logging
import os
import platform
import shutil
import threading
import time
import uuid
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    Hashable,
    List,
    Mapping,
    Optional,
    Sequence,
    Union,
)

import tvm_ffi
from filelock import FileLock

from ..compilation_context import CompilationContext
from . import env as jit_env
from .cpp_ext import generate_ninja_build_for_op, get_nvcc_parallelism_flags, run_ninja
from .utils import write_if_different

os.makedirs(jit_env.FLASHINFER_WORKSPACE_DIR, exist_ok=True)
# Note: Do NOT create FLASHINFER_CSRC_DIR here - it's the package directory
# which may be read-only after installation


class MissingJITCacheError(RuntimeError):
    """
    Exception raised when JIT compilation is disabled and the JIT cache
    does not contain the required precompiled module.

    This error indicates that a module needs to be added to the JIT cache
    build configuration.

    Attributes:
        spec: JitSpec of the missing module
        message: Error message
    """

    def __init__(self, message: str, spec: Optional["JitSpec"] = None):
        self.spec = spec
        super().__init__(message)


class FlashInferJITLogger(logging.Logger):
    def __init__(self, name):
        super().__init__(name)
        logging_level = os.getenv("FLASHINFER_LOGGING_LEVEL", "info")
        self.setLevel(logging_level.upper())
        self.addHandler(logging.StreamHandler())
        log_path = jit_env.FLASHINFER_WORKSPACE_DIR / "flashinfer_jit.log"
        if not os.path.exists(log_path):
            # create an empty file
            with open(log_path, "w") as f:  # noqa: F841
                pass
        self.addHandler(logging.FileHandler(log_path))
        # set the format of the log
        self.handlers[0].setFormatter(
            logging.Formatter(
                "%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - flashinfer.jit: %(message)s"
            )
        )
        self.handlers[1].setFormatter(
            logging.Formatter(
                "%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - flashinfer.jit: %(message)s"
            )
        )

    def debug_once(self, msg: str, *args: Hashable) -> None:
        """
        As [`debug`][logging.Logger.debug], but subsequent calls with
        the same message are silently dropped.
        """
        self._print_once(self.debug, msg, *args)

    def info_once(self, msg: str, *args: Hashable) -> None:
        """
        As [`info`][logging.Logger.info], but subsequent calls with
        the same message are silently dropped.
        """
        self._print_once(self.info, msg, *args)

    def warning_once(self, msg: str, *args: Hashable) -> None:
        """
        As [`warning`][logging.Logger.warning], but subsequent calls with
        the same message are silently dropped.
        """
        self._print_once(self.warning, msg, *args)

    @functools.lru_cache(maxsize=None)
    def _print_once(self, log_method, msg: str, *args: Hashable) -> None:
        """Helper method to log messages only once per unique (msg, args) combination."""
        # Note: stacklevel=3 to show the caller's location, not this helper method
        log_method(msg, *args, stacklevel=3)


logger = FlashInferJITLogger("flashinfer.jit")

# Windows cannot remove or replace a DLL that is loaded, so the shared .so is
# never swapped under a loader there and pinning is not needed.
_CAN_PIN_LOADED_LIBRARIES = platform.system() != "Windows"
# Pins of an older build are removed after this long. A process only needs its
# pin between releasing the build lock and loading, which takes seconds.
_STALE_PIN_SECONDS = 3600


def _record_jit_build(toolchain: str, name: str, seconds: float) -> None:
    """Append one build's wall time to ``FLASHINFER_JIT_BUILD_LOG`` as JSONL.

    Lets CI attribute compile time to each toolchain. A single ``O_APPEND``
    write of one short line keeps concurrent test processes from
    interleaving records. Builds that find everything up to date (ninja
    no-ops) are recorded too; their near-zero times show up as such.
    """
    log_path = os.environ.get("FLASHINFER_JIT_BUILD_LOG")
    if not log_path:
        return
    line = json.dumps(
        {
            "toolchain": toolchain,
            "name": name,
            "seconds": round(seconds, 3),
            "pid": os.getpid(),
            "time": round(time.time(), 3),
        }
    )
    try:
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, (line + "\n").encode())
        finally:
            os.close(fd)
    except OSError as e:
        logger.warning_once("Cannot write JIT build log %s: %s", log_path, str(e))


def refresh_current_compilation_context() -> CompilationContext:
    """Refresh the cached compilation context in place.

    Many JIT modules import ``current_compilation_context`` directly from this
    module, so mutating the shared object keeps those aliases in sync while
    still allowing us to re-probe the currently visible CUDA devices.
    """

    refreshed = CompilationContext()
    current_compilation_context.TARGET_CUDA_ARCHS.clear()
    current_compilation_context.TARGET_CUDA_ARCHS.update(refreshed.TARGET_CUDA_ARCHS)
    return current_compilation_context


def check_cuda_arch():
    compilation_context = current_compilation_context
    # Retry empty detection, but trust populated metadata: forked workers must
    # reuse the parent's architecture set without reinitializing CUDA.
    if not compilation_context.TARGET_CUDA_ARCHS:
        compilation_context = refresh_current_compilation_context()
    # Collect all detected CUDA architectures
    eligible = False
    for major, minor in compilation_context.TARGET_CUDA_ARCHS:
        if major >= 8:
            eligible = True
        elif major == 7 and minor.isdigit():
            if int(minor) >= 5:
                eligible = True

    # Raise error only if all detected architectures are lower than sm75
    if not eligible:
        raise RuntimeError(
            "FlashInfer requires GPUs with sm75 or higher. "
            f"Detected TARGET_CUDA_ARCHS={sorted(compilation_context.TARGET_CUDA_ARCHS)}."
        )


def clear_cache_dir():
    if os.path.exists(jit_env.FLASHINFER_JIT_DIR):
        import shutil

        shutil.rmtree(jit_env.FLASHINFER_JIT_DIR)


common_nvcc_flags = [
    "-DFLASHINFER_ENABLE_FP8_E8M0",
    "-DFLASHINFER_ENABLE_FP4_E2M1",
]
sm89_nvcc_flags = [
    "-gencode=arch=compute_89,code=sm_89",
    "-DFLASHINFER_ENABLE_FP8_E8M0",
]
sm90a_nvcc_flags = [
    "-gencode=arch=compute_90a,code=sm_90a",
    "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
] + common_nvcc_flags
sm100a_nvcc_flags = ["-gencode=arch=compute_100a,code=sm_100a"] + common_nvcc_flags
sm103a_nvcc_flags = ["-gencode=arch=compute_103a,code=sm_103a"] + common_nvcc_flags
sm100f_nvcc_flags = ["-gencode=arch=compute_100f,code=sm_100f"] + common_nvcc_flags
sm107a_nvcc_flags = ["-gencode=arch=compute_107a,code=sm_107a"] + common_nvcc_flags
sm110a_nvcc_flags = ["-gencode=arch=compute_110a,code=sm_110a"] + common_nvcc_flags
sm120a_nvcc_flags = ["-gencode=arch=compute_120a,code=sm_120a"] + common_nvcc_flags
sm120f_nvcc_flags = ["-gencode=arch=compute_120f,code=sm_120f"] + common_nvcc_flags
sm121a_nvcc_flags = ["-gencode=arch=compute_121a,code=sm_121a"] + common_nvcc_flags

current_compilation_context = CompilationContext()


@dataclasses.dataclass
class JitSpecStatus:
    """Status information for a JitSpec"""

    name: str
    created_at: datetime
    is_compiled: bool
    library_path: Optional[Path]
    sources: List[Path]
    needs_device_linking: bool

    @property
    def status(self) -> str:
        if self.is_compiled:
            return "Compiled"
        else:
            return "Not Compiled"


class JitSpecRegistry:
    """Global registry to track all JitSpecs"""

    def __init__(self):
        self._specs: Dict[str, "JitSpec"] = {}
        self._creation_times: Dict[str, datetime] = {}

    def register(self, spec: "JitSpec") -> None:
        """Register a new JitSpec"""
        if spec.name not in self._specs:
            self._specs[spec.name] = spec
            self._creation_times[spec.name] = datetime.now()

    def get_all_specs(self) -> Dict[str, "JitSpec"]:
        """Get all registered JitSpecs"""
        return self._specs.copy()

    def get_spec_status(self, name: str) -> Optional[JitSpecStatus]:
        """Get status for a specific JitSpec"""
        if name not in self._specs:
            return None

        spec = self._specs[name]
        library_path = spec.get_library_path() if spec.is_compiled else None
        if isinstance(spec, JitSpecNvcc):
            sources = spec.sources
            needs_device_linking = spec.needs_device_linking
        else:
            # other backends have no source list.
            sources = []
            needs_device_linking = False

        return JitSpecStatus(
            name=spec.name,
            created_at=self._creation_times[name],
            is_compiled=spec.is_compiled,
            library_path=library_path,
            sources=sources,
            needs_device_linking=needs_device_linking,
        )

    def get_all_statuses(self) -> List[JitSpecStatus]:
        """Get status for all registered JitSpecs"""
        statuses = []
        for name in self._specs:
            status = self.get_spec_status(name)
            if status:
                statuses.append(status)
        return statuses

    def get_stats(self) -> Dict[str, int]:
        """Get compilation statistics"""
        statuses = self.get_all_statuses()
        return {
            "total": len(statuses),
            "compiled": sum(1 for s in statuses if s.is_compiled),
            "not_compiled": sum(1 for s in statuses if not s.is_compiled),
        }


# Global registry instance
jit_spec_registry = JitSpecRegistry()


class JitSpec(abc.ABC):
    """Abstract base for JIT-compiled kernel modules.

    Concrete subclasses implement one compilation toolchain each
    (``JitSpecNvcc`` for nvcc/ninja modules, ``JitSpecCuteDsl`` for CuTe-DSL
    kernels; future DSLs follow the same shape). The shared lifecycle policy
    lives in the concrete `build_and_load` template method: cached-
    artifact fast path, cross-process locking with a double-check, and
    ``FLASHINFER_DISABLE_JIT`` enforcement.

    Subclass contract:

    - `try_load` returns the cached artifact only when it is present
      AND known-valid; it may conservatively return ``None`` even when
      artifacts exist (e.g. nvcc delegates JIT-path freshness to ninja, so
      only the AOT artifact is returned here).
    - `build` produces or refreshes on-disk artifacts. It must be
      idempotent and may be internally incremental. It runs under the
      ``lock_path`` lock when invoked via `build_and_load`, so it must
      not re-acquire that lock.
    - `load` loads the artifact that `build` produced. It may
      return an object retained in memory by `build` instead of
      re-reading from disk. It runs after the lock is released: loading
      CUDA code can wait on queued GPU work, which may in turn wait on
      another process that is blocked on the lock. For the same reason,
      an artifact another process built while we waited for the lock is
      detected under the lock with `is_compiled` and loaded with
      `try_load` only after release.
    - Another process may rebuild the artifact once the lock is released.
      A spec whose `build` does not publish atomically must override
      `_prepare_load` so that `load` still reads this process's build.
    """

    name: str
    # Label for build timing records (FLASHINFER_JIT_BUILD_LOG).
    toolchain: ClassVar[str] = "unknown"

    @property
    @abc.abstractmethod
    def lock_path(self) -> Path: ...

    @property
    @abc.abstractmethod
    def is_compiled(self) -> bool:
        """Whether a valid on-disk artifact exists for this spec."""
        ...

    @abc.abstractmethod
    def get_library_path(self) -> Path:
        """Path of the primary on-disk artifact (.so / .o)."""
        ...

    def get_library_paths(self) -> tuple[Path, ...]:
        """Paths of all on-disk artifacts used by this spec."""
        return (self.get_library_path(),)

    @abc.abstractmethod
    def try_load(self) -> Optional[Any]:
        """Return the cached artifact, or None when absent or not known-valid.

        Exception contract: must NOT raise for artifact-level problems
        (missing, stale, corrupt, unloadable) — log and return None so
        build_and_load() falls through to build(). An exception escaping
        try_load() is a programming error and propagates.
        """
        ...

    @abc.abstractmethod
    def build(self) -> None:
        """Produce or refresh on-disk artifacts.

        Exception contract: must raise when no usable kernel can result
        (compilation failure, JIT disabled for direct callers). If the
        kernel compiles but writing it to disk fails, build() may log and
        continue instead of raising, as long as load() can still return
        the compiled kernel (e.g. kept in memory).
        """
        ...

    @abc.abstractmethod
    def load(self) -> Any:
        """Load the artifact that build() produced; raises on failure.

        Called by build_and_load() only after a successful build(), so a
        failure here is a genuine error, not a cache miss.
        """
        ...

    def build_and_load(self) -> Any:
        cached = self.try_load()
        if cached is not None:
            return cached

        if os.environ.get("FLASHINFER_DISABLE_JIT"):
            raise MissingJITCacheError(
                "JIT compilation is disabled via FLASHINFER_DISABLE_JIT "
                "environment variable, but the required module is not "
                "found in the JIT cache. Please add the missing module "
                "to the JIT cache build configuration.",
                spec=self,
            )

        try:
            lock = FileLock(self.lock_path, thread_local=False)
            lock.acquire()
        except OSError as e:  # creating tmp/ or opening the lock file
            return self._build_and_load_without_lock(e)
        try:
            # Another process may have built the artifact while we waited.
            # Only check for it here: loading it waits until after release.
            if self._built_while_waiting():
                loader = self._load_built_while_waiting
            else:
                self._timed_build()
                loader = self._prepare_load()
                if loader is None:
                    return self.load()
        return loader()

    def _built_while_waiting(self) -> bool:
        """Called under the lock: whether a valid artifact now exists. Must not load it."""
        return self.is_compiled

    def _load_built_while_waiting(self) -> Any:
        cached = self.try_load()
        if cached is not None:
            return cached
        # Invalidated or unloadable after the lock was released. This is rare,
        # so rebuild and load under the lock rather than retry.
        with FileLock(self.lock_path, thread_local=False):
            cached = self.try_load()
            if cached is not None:
                return cached
            self._timed_build()
            return self.load()
        finally:
            lock.release()

    def _build_and_load_without_lock(self, error: OSError) -> Any:
        """Called when the build lock cannot be taken, e.g. a read-only JIT dir."""
        raise error

    def _prepare_load(self) -> Optional[Callable[[], Any]]:
        """Called under the lock after build(); returns what to call after it.

        Returning None loads while the lock is still held. The default loads
        after release, which is safe when build() publishes atomically.
        """
        return self.load

    def _timed_build(self) -> None:
        started = time.perf_counter()
        self.build()
        _record_jit_build(self.toolchain, self.name, time.perf_counter() - started)


class _HeterogeneousAOTModule:
    """Dispatch calls across architecture-specific copies of one AOT module."""

    def __init__(
        self,
        loaded_modules: Sequence[tuple[jit_env.AOTArtifact, Any]],
        fallback_loader: Callable[[], Any],
    ) -> None:
        self._loaded_modules = tuple(loaded_modules)
        self._fallback_loader = fallback_loader
        self._fallback_module: Any = None
        self._fallback_lock = threading.Lock()
        self._attribute_cache: Dict[str, Any] = {}

    def _get_fallback_module(self) -> Any:
        if self._fallback_module is None:
            with self._fallback_lock:
                if self._fallback_module is None:
                    self._fallback_module = self._fallback_loader()
        return self._fallback_module

    def _select_attribute(
        self,
        accessor: Callable[[Any], Any],
        candidates: Sequence[tuple[jit_env.AOTArtifact, Any]],
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        target_architectures = jit_env._cuda_architectures_for_call(args, kwargs)
        ranked = []
        if target_architectures:
            for artifact, attribute in candidates:
                if artifact.cuda_architectures is None:
                    continue
                score = jit_env._provider_compatibility_score(
                    artifact.cuda_architectures, target_architectures
                )
                if score is not None:
                    ranked.append((score, artifact.provider_id, attribute))
        elif len(candidates) == 1:
            return candidates[0][1]

        if ranked:
            return max(ranked, key=lambda candidate: candidate[:2])[2]
        return accessor(self._get_fallback_module())

    def _get_dispatched_attribute(self, accessor: Callable[[Any], Any]) -> Any:
        candidates = []
        for artifact, module in self._loaded_modules:
            try:
                candidates.append((artifact, accessor(module)))
            except (AttributeError, KeyError):
                continue

        if candidates and all(callable(attribute) for _, attribute in candidates):

            def dispatch(*args: Any, **kwargs: Any) -> Any:
                attribute = self._select_attribute(accessor, candidates, args, kwargs)
                return attribute(*args, **kwargs)

            return dispatch
        return self._select_attribute(accessor, candidates, (), {})

    def __getattr__(self, name: str) -> Any:
        try:
            return self._attribute_cache[name]
        except KeyError:
            attribute = self._get_dispatched_attribute(
                lambda module: getattr(module, name)
            )
            self._attribute_cache[name] = attribute
            return attribute

    def __getitem__(self, key: Any) -> Any:
        return self._get_dispatched_attribute(lambda module: module[key])

    def _resolve_for_current_device(self) -> Any:
        """Resolve an AOT copy or build the fallback before a captured call."""
        return self._select_attribute(
            lambda module: module, self._loaded_modules, (), {}
        )


@dataclasses.dataclass
class JitSpecNvcc(JitSpec):
    toolchain: ClassVar[str] = "nvcc"
    name: str
    sources: List[Path]
    extra_cflags: Optional[List[str]]
    extra_cuda_cflags: Optional[List[str]]
    extra_ldflags: Optional[List[str]]
    extra_include_dirs: Optional[List[Path]]
    is_class: bool = False
    needs_device_linking: bool = False
    post_load_adapter: Optional[Callable[[Any], Any]] = None
    embedded_cubin_factory: Optional[Callable[[Path], Mapping[str, Path]]] = None
    extra_cuda_cflags_by_source: Optional[Mapping[Path, List[str]]] = None

    @property
    def ninja_path(self) -> Path:
        return jit_env.FLASHINFER_JIT_DIR / self.name / "build.ninja"

    @property
    def build_dir(self) -> Path:
        return jit_env.FLASHINFER_JIT_DIR / self.name

    @property
    def jit_library_path(self) -> Path:
        return (
            jit_env.FLASHINFER_JIT_DIR / self.name / jit_env.jit_library_name(self.name)
        )

    def get_library_path(self) -> Path:
        if self.is_aot:
            return self.aot_path
        return self.jit_library_path

    def get_library_paths(self) -> tuple[Path, ...]:
        artifacts = self.aot_artifacts
        if artifacts:
            return tuple(artifact.path for artifact in artifacts)
        return (self.jit_library_path,)

    def get_object_paths(self) -> List[Path]:
        object_paths = []
        jit_dir = self.build_dir
        for source in self.sources:
            is_cuda = source.suffix == ".cu"
            object_suffix = ".cuda.o" if is_cuda else ".o"
            obj_name = f"{source.parent.name}_{source.stem}{object_suffix}"
            object_paths.append(jit_dir / obj_name)
        return object_paths

    @property
    def aot_path(self) -> Path:
        return jit_env.get_aot_path(self.name)

    @property
    def aot_artifacts(self) -> tuple[jit_env.AOTArtifact, ...]:
        return jit_env.get_aot_artifacts(self.name)

    @property
    def is_aot(self) -> bool:
        return bool(self.aot_artifacts)

    @property
    def is_compiled(self) -> bool:
        return self.get_library_path().exists()

    @property
    def lock_path(self) -> Path:
        return get_tmpdir() / f"{self.name}.lock"

    def write_ninja(self) -> None:
        ninja_path = self.ninja_path
        self.build_dir.mkdir(parents=True, exist_ok=True)
        embedded_cubins = (
            self.embedded_cubin_factory(self.build_dir)
            if self.embedded_cubin_factory is not None
            else None
        )
        content = generate_ninja_build_for_op(
            name=self.name,
            sources=self.sources,
            extra_cflags=self.extra_cflags,
            extra_cuda_cflags=self.extra_cuda_cflags,
            extra_ldflags=self.extra_ldflags,
            extra_include_dirs=self.extra_include_dirs,
            needs_device_linking=self.needs_device_linking,
            embedded_cubins=embedded_cubins,
            extra_cuda_cflags_by_source=self.extra_cuda_cflags_by_source,
        )
        write_if_different(ninja_path, content)

    @property
    def is_ninja_generated(self) -> bool:
        return self.ninja_path.exists()

    def try_load(self) -> Optional[Any]:
        # Only the AOT artifact is known-valid without building.
        # The freshness of the JIT-path .so is owned by ninja's dependency scan,
        # so a cache miss here routes build_and_load() through build(),
        # where ninja no-ops if everything is up to date.
        artifacts = self.aot_artifacts
        if artifacts:
            loaded_modules = []
            for artifact in artifacts:
                try:
                    module = self.load(artifact.path)
                except Exception as e:
                    logger.warning(
                        f"Failed to load AOT artifact {artifact.path}: {e}. "
                        "Trying another provider or falling back to JIT build."
                    )
                    continue
                if artifact.cuda_architectures is None:
                    return module
                loaded_modules.append((artifact, module))

            if not loaded_modules:
                return None
            target_architectures = jit_env._target_cuda_architectures()
            if len(loaded_modules) == 1:
                provider_architectures = loaded_modules[0][0].cuda_architectures
                assert provider_architectures is not None
                if jit_env._provider_covers_targets(
                    provider_architectures, target_architectures
                ):
                    return loaded_modules[0][1]
            return _HeterogeneousAOTModule(
                loaded_modules, self._build_and_load_jit_fallback
            )
        return None

    def _built_while_waiting(self) -> bool:
        # The .so existing does not make it fresh: ninja decides that in build().
        return False

    def _build_and_load_jit_fallback(self) -> Any:
        with FileLock(self.lock_path, thread_local=False):
            self._timed_build()
            loader = self._prepare_load()
            if loader is None:
                return self.load()
        return loader()

    def _prepare_load(self) -> Optional[Callable[[], Any]]:
        # The linker writes the .so in place (GNU ld and gold unlink and
        # recreate it), so after the lock is released another process can
        # relink it while we load (#1467). Hard-link this build's inode to a
        # private path and load that instead. The pin keeps the basename, so
        # debuggers and profilers still show <name>.so, and it is not removed
        # after loading, so the mapping is never shown as "(deleted)".
        if not _CAN_PIN_LOADED_LIBRARIES:
            return None
        try:
            pin = self._pin_library()
        except OSError as e:
            # e.g. EXDEV, or EPERM from fs.protected_hardlinks on a shared cache.
            logger.debug(
                "Cannot pin %s for loading (%s); loading it under the build lock.",
                self.jit_library_path,
                e,
            )
            return None
        return functools.partial(self.load, pin)

    def _pin_library(self) -> Path:
        so = self.jit_library_path
        st = os.stat(so)
        pins = get_tmpdir() / "loaded" / self.name
        key = f"{st.st_ino}-{st.st_mtime_ns}"
        pin_dir = pins / key
        pin = pin_dir / so.name
        pin_dir.mkdir(parents=True, exist_ok=True)
        if not (pin.exists() and os.path.samefile(pin, so)):
            tmp = pin_dir / f".{so.name}.{uuid.uuid4().hex}.tmp"
            os.link(so, tmp)
            os.replace(tmp, pin)
        # Mark the pin as in use, so a process that rebuilds does not sweep it.
        os.utime(pin_dir)
        now = time.time()
        for entry in pins.iterdir():
            if entry.name == key:
                continue
            try:
                if now - entry.stat().st_mtime > _STALE_PIN_SECONDS:
                    shutil.rmtree(entry, ignore_errors=True)
            except OSError:
                pass
        return pin

    def build(self, verbose: Optional[bool] = None, need_lock: bool = False) -> None:
        if os.environ.get("FLASHINFER_DISABLE_JIT"):
            raise MissingJITCacheError(
                "JIT compilation is disabled via FLASHINFER_DISABLE_JIT environment variable, "
                "but the required module is not found in the JIT cache. "
                "Please add the missing module to the JIT cache build configuration.",
                spec=self,
            )
        if verbose is None:
            verbose = os.environ.get("FLASHINFER_JIT_VERBOSE", "0") == "1"
        lock = (
            FileLock(self.lock_path, thread_local=False) if need_lock else nullcontext()
        )
        with lock:
            is_cold_build = not self.jit_library_path.exists()
            self.write_ninja()
            if is_cold_build:
                logger.info_once(
                    "Building JIT module %s; this can take several minutes on "
                    "first use.",
                    self.name,
                )
                if not jit_env.has_flashinfer_jit_cache():
                    logger.warning_once(
                        "flashinfer-jit-cache is not installed, so FlashInfer "
                        "compiles its kernels on first use. Run `flashinfer "
                        "download-kernels` to install the prebuilt kernels for "
                        "this version; they are served from "
                        "https://flashinfer.ai/whl/cuXYZ (e.g. cu130), not PyPI."
                    )
            run_ninja(self.build_dir, self.ninja_path, verbose)

    def load(self, so_path: Optional[Path] = None):
        module = tvm_ffi.load_module(str(so_path or self.jit_library_path))
        if self.post_load_adapter is not None:
            return self.post_load_adapter(module)
        return module

    def get_compile_commands(self) -> List[dict]:
        """
        Generate compile_commands.json entries for this JitSpec.

        Returns:
            A list of dictionaries, each representing a compile command entry
            for a source file in this JitSpec.
        """
        from .cpp_ext import (
            get_cuda_path,
            build_common_cflags,
            build_common_cuda_flags,
            build_cflags,
            build_cuda_cflags,
            is_windows,
        )

        cuda_home = get_cuda_path()

        # Build flags
        common_cflags = build_common_cflags(cuda_home, self.extra_include_dirs)
        common_cuda_flags = build_common_cuda_flags(common_cflags)
        cflags = build_cflags(common_cflags, self.extra_cflags)
        cuda_cflags = build_cuda_cflags(common_cflags, self.extra_cuda_cflags)

        # Expand the common flag lists first (they have $cuda_home placeholders)
        common_cflags_expanded = [
            flag.replace("$cuda_home", cuda_home) for flag in common_cflags
        ]
        common_cuda_flags_expanded = [
            flag.replace("$cuda_home", cuda_home) for flag in common_cuda_flags
        ]

        # Replace the $common_cflags, $common_cuda_flags, $cuda_home and $name
        # placeholders the ninja rules use
        def expand_flags(
            flags: List[str], common_cflags_expanded: List[str]
        ) -> List[str]:
            expanded = []
            for flag in flags:
                if flag == "$common_cflags":
                    expanded.extend(common_cflags_expanded)
                elif flag == "$common_cuda_flags":
                    for cuda_flag in common_cuda_flags_expanded:
                        expanded.append(cuda_flag.replace("$name", self.name))
                elif "$cuda_home" in flag:
                    expanded.append(flag.replace("$cuda_home", cuda_home))
                else:
                    expanded.append(flag)
            return expanded

        cflags_expanded = expand_flags(cflags, common_cflags_expanded)
        cuda_cflags_expanded = expand_flags(cuda_cflags, common_cflags_expanded)
        cuda_cflags_by_source = {
            Path(source).resolve(): expand_flags(
                build_cuda_cflags(common_cflags, flags), common_cflags_expanded
            )
            for source, flags in (self.extra_cuda_cflags_by_source or {}).items()
        }

        # Get compilers. The Windows ninja rules compile C++ with cl.exe (CXX is
        # not consulted), write the object through /Fo and quote every path.
        def quote(text: str) -> str:
            return f'"{text}"' if is_windows else text

        cxx = "cl.exe" if is_windows else os.environ.get("CXX", "c++")
        nvcc = quote(os.environ.get("FLASHINFER_NVCC", f"{cuda_home}/bin/nvcc"))

        # Build directory
        build_dir = str(self.build_dir.resolve())

        # Generate entries for each source file
        compile_commands = []
        for source in self.sources:
            is_cuda = source.suffix == ".cu"

            if is_cuda:
                compiler = nvcc
                flags = cuda_cflags_by_source.get(
                    source.resolve(), cuda_cflags_expanded
                )
                object_suffix = ".cuda.o"
            else:
                compiler = cxx
                flags = cflags_expanded
                object_suffix = ".o"

            obj_name = source.with_suffix(object_suffix).name
            output_file = os.path.join(build_dir, obj_name)

            # Build the command string
            command_parts = [compiler, "-c", quote(str(source.resolve()))]
            command_parts += flags
            if is_windows and not is_cuda:
                command_parts.append(f"/Fo{quote(output_file)}")
            else:
                command_parts += ["-o", quote(output_file)]

            compile_commands.append(
                {
                    "directory": build_dir,
                    "command": " ".join(command_parts),
                    "file": str(source.resolve()),
                }
            )

        return compile_commands


def gen_jit_spec(
    name: str,
    sources: Sequence[Union[str, Path]],
    extra_cflags: Optional[List[str]] = None,
    extra_cuda_cflags: Optional[List[str]] = None,
    extra_ldflags: Optional[List[str]] = None,
    extra_include_paths: Optional[List[Union[str, Path]]] = None,
    needs_device_linking: bool = False,
    post_load_adapter: Optional[Callable[[Any], Any]] = None,
    embedded_cubin_factory: Optional[Callable[[Path], Mapping[str, Path]]] = None,
    use_fast_math: bool = True,
    extra_cuda_cflags_by_source: Optional[Mapping[Union[str, Path], List[str]]] = None,
) -> JitSpec:
    """Create a CUDA build specification.

    For named CUDA sources, ``extra_cuda_cflags_by_source`` replaces the shared
    ``extra_cuda_cflags`` and opts out of the default ``-use_fast_math``. Other
    build defaults still apply; request fast math explicitly when required.
    Sources absent from the mapping retain the shared flags and defaults,
    including the module-wide ``use_fast_math`` setting.
    """
    check_cuda_arch()
    is_windows = platform.system() == "Windows"
    # Use FLASHINFER_JIT_DEBUG if set, otherwise use FLASHINFER_JIT_VERBOSE (for backward compatibility)
    debug_env = os.environ.get("FLASHINFER_JIT_DEBUG")
    verbose_env = os.environ.get("FLASHINFER_JIT_VERBOSE", "0")
    debug = (debug_env if debug_env is not None else verbose_env) == "1"

    # Only add default C++ standard if not specified in extra flags
    cflags_has_std = extra_cflags is not None and any(
        f.startswith("-std=") for f in extra_cflags
    )
    cuda_cflags_has_std = extra_cuda_cflags is not None and any(
        f.startswith("-std=") for f in extra_cuda_cflags
    )

    cflags = ["/Od" if debug else "-O2"] if is_windows else ["-Wno-switch-bool"]
    if not cflags_has_std:
        if is_windows:
            cflags.insert(0, "/std:c++20")
            cflags.insert(1, "/DNOMINMAX")
            cflags.insert(2, "/Zc:preprocessor")
        else:
            cflags.insert(0, "-std=c++17")

    cuda_cflags = [
        *get_nvcc_parallelism_flags(),
        "-Xfatbin=-compress-all",  # Ensure all device binaries are compressed
        "--compress-mode=size",
        "-DFLASHINFER_ENABLE_F16",
        "-DFLASHINFER_ENABLE_BF16",
        "-DFLASHINFER_ENABLE_FP8_E4M3",
        "-DFLASHINFER_ENABLE_FP8_E5M2",
    ]
    if use_fast_math:
        cuda_cflags.insert(len(get_nvcc_parallelism_flags()), "-use_fast_math")
    if is_windows:
        cuda_cflags.insert(0, "-Xcompiler /Od" if debug else "-O2")
    if not cuda_cflags_has_std:
        cuda_cflags.insert(0, "-std=c++20" if is_windows else "-std=c++17")

    if debug:
        if not is_windows:
            cflags += ["-O0", "-g"]
            cuda_cflags += ["-g", "-O0"]
        cuda_cflags += [
            "--device-debug",
            "-lineinfo",
            "--ptxas-options=-v",
            "-DCUTLASS_DEBUG_TRACE_LEVEL=2",
        ]
    elif not is_windows:
        # non debug mode
        cuda_cflags += ["-DNDEBUG", "-O3"]
        cflags += ["-DNDEBUG", "-O3"]
    else:
        # non debug mode on Windows: -O2 is set above, NDEBUG as on Linux
        cuda_cflags += ["-DNDEBUG"]
        cflags += ["-DNDEBUG"]

    # useful for ncu source correlation
    if os.environ.get("FLASHINFER_JIT_LINEINFO", "0") == "1":
        cuda_cflags += ["-lineinfo"]

    if is_windows:
        cuda_cflags.append("--disable-warnings")
        # The generated Cake host bindings use GNU __builtin_*_overflow, which the MSVC host lacks.
        compat_header = (
            jit_env.FLASHINFER_INCLUDE_DIR / "flashinfer" / "windows_builtin_compat.h"
        )
        cuda_cflags.append(f'-include "{compat_header}"')

    if extra_cflags is not None:
        cflags += extra_cflags
    cuda_cflags_by_source = None
    if extra_cuda_cflags_by_source is not None:
        cuda_sources = {
            Path(source).resolve() for source in sources if Path(source).suffix == ".cu"
        }
        cuda_cflags_by_source = {}
        for raw_source, source_flags in extra_cuda_cflags_by_source.items():
            source = Path(raw_source).resolve()
            if source not in cuda_sources:
                raise ValueError(
                    f"CUDA flags refer to a source outside this JIT spec: {source}"
                )
            source_defaults = [
                flag
                for flag in cuda_cflags
                if flag != "-use_fast_math" and not flag.startswith("-std=")
            ]
            if not any(flag.startswith("-std=") for flag in source_flags):
                source_defaults.insert(0, "-std=c++20" if is_windows else "-std=c++17")
            cuda_cflags_by_source[source] = source_defaults + list(source_flags)
    if is_windows:
        cflags = list(dict.fromkeys(cflags))
    if extra_cuda_cflags is not None:
        cuda_cflags += extra_cuda_cflags

    spec = JitSpecNvcc(
        name=name,
        sources=[Path(x) for x in sources],
        extra_cflags=cflags,
        extra_cuda_cflags=cuda_cflags,
        extra_ldflags=extra_ldflags,
        extra_include_dirs=(
            [Path(x) for x in extra_include_paths]
            if extra_include_paths is not None
            else None
        ),
        needs_device_linking=needs_device_linking,
        post_load_adapter=post_load_adapter,
        embedded_cubin_factory=embedded_cubin_factory,
        extra_cuda_cflags_by_source=cuda_cflags_by_source,
    )

    # Register the spec in the global registry
    jit_spec_registry.register(spec)

    return spec


def get_tmpdir() -> Path:
    # TODO(lequn): Try /dev/shm first. This should help Lock on NFS.
    tmpdir = jit_env.FLASHINFER_JIT_DIR / "tmp"
    if not tmpdir.exists():
        tmpdir.mkdir(parents=True, exist_ok=True)
    return tmpdir


def build_jit_specs(
    specs: List[JitSpec],
    verbose: bool = False,
    skip_prebuilt: bool = True,
) -> None:
    lines: List[str] = []
    for spec in specs:
        if not isinstance(spec, JitSpecNvcc):
            raise TypeError(
                f"build_jit_specs only supports nvcc modules, got "
                f"{type(spec).__name__} for {spec.name}"
            )
        if skip_prebuilt and spec.aot_path.exists():
            continue
        spec_path = str(spec.ninja_path)
        if platform.system() == "Windows":
            spec_path = spec_path.replace(":\\", "$:\\")
        lines.append(f"subninja {spec_path}")
        with FileLock(spec.lock_path, thread_local=False):
            spec.write_ninja()
    if not lines:
        return

    num_modules = len(lines)
    lines = ["ninja_required_version = 1.3"] + lines + [""]

    tmpdir = get_tmpdir()
    with FileLock(tmpdir / "flashinfer_jit.lock", thread_local=False):
        ninja_path = tmpdir / "flashinfer_jit.ninja"
        write_if_different(ninja_path, "\n".join(lines))
        prebuild_max_jobs = os.environ.get("FLASHINFER_JIT_PREBUILD_MAX_JOBS")
        started = time.perf_counter()
        run_ninja(
            jit_env.FLASHINFER_JIT_DIR,
            ninja_path,
            verbose,
            max_jobs=(
                int(prebuild_max_jobs)
                if prebuild_max_jobs is not None and prebuild_max_jobs.isdigit()
                else None
            ),
        )
        _record_jit_build(
            JitSpecNvcc.toolchain,
            f"prebuild[{num_modules} modules]",
            time.perf_counter() - started,
        )
