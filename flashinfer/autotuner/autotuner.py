import bisect
import contextlib
import copy
import functools
import hashlib
import importlib
import inspect
import logging
import itertools
import json
import os
import pkgutil
import statistics
import tempfile
import threading
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Callable,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    TypeAlias,
    cast,
)

import torch
import tqdm
from packaging.version import InvalidVersion, Version

from flashinfer.api_logging import (
    _warn_from_external_caller,
    cake_auto_candidates_enabled,
)
from flashinfer.autotune_cache import _ManagedCacheRecord, _hydrate_from_store
from flashinfer.tllm_utils import delay_kernel, get_trtllm_utils_module
from flashinfer.utils import (
    next_positive_power_of_2,
    is_confidential_compute,
    get_globaltimer_kernel,
    make_l2_flush,
)

from flashinfer.jit.core import logger
from flashinfer.version import __version__ as _flashinfer_version
from flashinfer.autotuner._graph_timing import profile_graph_pool
from flashinfer.autotuner.initializers import (
    TensorInitializer,
    autotuner_initializer_rand_scaled,
)
from flashinfer.autotuner.protocol import (
    T,
    TuningContext,
    TuningProtocol,
    _protocol_cache_key,
    _tuning_scope,
)
from flashinfer.autotuner._resources import tuning_resources_scope

# This version should be updated whenever the nvfp4_cutlass backend is changed,
# such as when new kernels or configs are added. In such cases, the tuning configs
# should also be updated. Currently, this process is manual, but it should be automated in the future.
_nvfp4_cutlass_version = "0.1"


def _tactic_to_json(tactic: Any) -> Any:
    """Convert a tactic value to a JSON-compatible format.

    Any iterable (tuples, lists, C++ Array objects from TVM FFI, etc.) is
    recursively converted to plain Python lists so that ``json.dump`` can
    serialize them.  Scalars (int, float, bool, None) are returned as-is.
    """
    if isinstance(tactic, (tuple, list)):
        return [_tactic_to_json(v) for v in tactic]
    # Handle foreign iterable types (e.g. TVM FFI Array<int64_t>) that are
    # not plain tuple/list but still support iteration.
    if hasattr(tactic, "__iter__") and not isinstance(tactic, (str, bytes, dict)):
        return [_tactic_to_json(v) for v in tactic]
    if isinstance(tactic, bool):
        return tactic
    # Coerce numpy / pybind int types to plain Python int for JSON safety.
    if isinstance(tactic, int):
        return int(tactic)
    return tactic


def _json_to_tactic(val: Any) -> Any:
    """Convert a JSON-deserialized tactic value back to its original format.

    Lists (and tuples containing lists) are recursively converted to tuples so
    that compound tactics (e.g. CuteDSL's (tile_size, gemm1_tactic, gemm2_tactic)
    or cuDNN's (engine_id, knob_items)) are restored to their expected tuple form.
    """
    if isinstance(val, (list, tuple)):
        return tuple(_json_to_tactic(v) for v in val)
    return val


def _tactic_to_json_hashable(tactic):
    """Convert a tactic to a hashable form suitable for storing in a set.

    Like ``_tactic_to_json`` but returns tuples instead of lists so the
    result can be added to a ``set`` or used as a dict key.
    """
    if isinstance(tactic, (tuple, list)):
        return tuple(_tactic_to_json_hashable(v) for v in tactic)
    if hasattr(tactic, "__iter__") and not isinstance(tactic, (str, bytes, dict)):
        return tuple(_tactic_to_json_hashable(v) for v in tactic)
    if isinstance(tactic, bool):
        return tactic
    if isinstance(tactic, int):
        return int(tactic)
    return tactic


def round_to_nearest_bucket(
    x: int, buckets: Sequence[int], round_map: bool = False
) -> int:
    """Map *x* to the nearest bucket using floor or ceil semantics.

    Args:
        x: The value to map.
        buckets: Bucket values in **ascending** order.  Must not be empty.
        round_map: Rounding direction.

            * ``False`` (default) -- **floor**: return the largest bucket
              that is ``<= x``.  If *x* is smaller than every bucket, the
              smallest bucket is returned (clamped).
            * ``True`` -- **ceil**: return the smallest bucket that is
              ``>= x``.  If *x* is larger than every bucket, the largest
              bucket is returned (clamped).

    Returns:
        The matched bucket value.  Always one of the elements in *buckets*.

    Examples::

        >>> round_to_nearest_bucket(350, [100, 200, 500, 1000])
        200
        >>> round_to_nearest_bucket(350, [100, 200, 500, 1000], round_map=True)
        500
        >>> round_to_nearest_bucket(2000, [100, 200, 500, 1000], round_map=True)
        1000
    """
    if len(buckets) == 0:
        raise ValueError("buckets must be non-empty")
    if round_map:
        for b in buckets:
            if b >= x:
                return b
        return buckets[-1]
    else:
        for b in reversed(buckets):
            if b <= x:
                return b
        return buckets[0]


@functools.lru_cache(maxsize=16384)
def make_bucket_mapper(
    buckets: tuple[int, ...], round_map: bool = False
) -> Callable[[int], int]:
    """Create a mapper function for :class:`DynamicTensorSpec.map_to_tuning_buckets`.

    The returned callable maps any integer *x* to the nearest value in
    *buckets*, using floor or ceil semantics controlled by *round_map*.
    Duplicates in *buckets* are removed and values are sorted internally.

    Args:
        buckets: The set of allowed bucket values.
        round_map: If ``False`` (default) the mapper rounds **down** (floor);
            if ``True`` it rounds **up** (ceil).  In both cases the result is
            clamped to the bucket range -- see
            :func:`round_to_nearest_bucket` for details.

    Returns:
        A ``Callable[[int], int]`` suitable for passing as
        ``map_to_tuning_buckets`` to :class:`DynamicTensorSpec`.

    Examples::

        >>> mapper = make_bucket_mapper((100, 200, 500, 1000), round_map=False)
        >>> mapper(350)
        200
        >>> mapper_up = make_bucket_mapper((100, 200, 500, 1000), round_map=True)
        >>> mapper_up(350)
        500
    """
    if len(buckets) == 0:
        raise ValueError("buckets must be non-empty")
    sorted_buckets = tuple(sorted(set(buckets)))

    def _mapper(x: int) -> int:
        return round_to_nearest_bucket(x, sorted_buckets, round_map)

    return _mapper


_METADATA_KEY = "_metadata"
_NAMESPACED_RECORDS_KEY = "_records"
_CACHE_GENERATION_KEY = "_generation"

# Metadata values a writer records when it cannot determine a field.
# ("None" covers files written by versions that stringified a null version
# report.)  A cache carrying these values is ignored on load, but — unlike a
# genuine environment mismatch — may be overwritten on save, so a poisoned
# file heals on the next tuned run instead of forcing a re-tune forever.
_INDETERMINATE_META_VALUES = (None, "unknown", "None")


# Advanced after every mutation of a _WinnerSourceDict (the winner caches and
# loaded configs of every AutoTuner), so AutoTuner.may_select_runner_class can
# memoize its scan of them. Read without the lock: a reader that sees an old
# value only rescans later.
_winner_sources_generation = 0
_winner_sources_generation_lock = threading.Lock()


def _advance_winner_sources_generation() -> None:
    global _winner_sources_generation
    with _winner_sources_generation_lock:
        _winner_sources_generation += 1


def _cache_observation_path(path: str) -> str:
    # os.replace follows directory symlinks but replaces a final symlink itself.
    abs_path = os.path.abspath(path)
    return os.path.join(
        os.path.realpath(os.path.dirname(abs_path)), os.path.basename(abs_path)
    )


class _WinnerSourceDict(dict):
    """A ``dict`` holding cache entries that :meth:`choose_one` can serve.

    Every mutating method advances ``_winner_sources_generation`` after the
    change, so a scan memoized at a generation reflects all entries until the
    generation moves. When ``file_key_generations`` is given, every write also
    stamps the exact key with an increasing tuning generation. Each group's
    portable file key tracks the newest generation among its live aliases.
    Reads are the plain ``dict`` methods.
    """

    __slots__ = (
        "_file_key_generations",
        "_key_generations",
        "_next_generation",
        "_track_aliases",
        "_slot_keys",
        "_multi_alias_slots",
        "_value_id_counts",
        "_shared_value_ids",
        "_hit_consumers",
        "_key_hit_consumers",
        "_slow_alias_count",
    )

    def __init__(
        self,
        file_key_generations: dict[tuple, int] | None = None,
        *,
        track_aliases: bool = False,
    ):
        super().__init__()
        self._file_key_generations = file_key_generations
        self._key_generations: dict[Any, int] = {}
        self._next_generation = itertools.count(1)

        self._track_aliases = track_aliases
        if track_aliases:
            self._slot_keys: dict[tuple, set] = {}
            self._multi_alias_slots: set[tuple] = set()
            self._value_id_counts: dict[int, int] = {}
            self._shared_value_ids: set[int] = set()
            # [key, winner, last weakref, runner id -> weakref, pruning threshold]
            self._hit_consumers: dict[int, list] = {}
            self._key_hit_consumers: dict[Any, list] = {}
            self._slow_alias_count = 0

    @staticmethod
    def _alias_slot(key):
        return key.collective_ranks, key.key_fields

    def _on_alias_add(self, key, value):
        slot = self._alias_slot(key)
        keys = self._slot_keys.setdefault(slot, set())
        keys.add(key)
        if len(keys) == 2:
            self._multi_alias_slots.add(slot)

        vid = id(value)
        count = self._value_id_counts.get(vid, 0) + 1
        self._value_id_counts[vid] = count
        if count == 2:
            # Interned tuples can be shared by unrelated keys. Save the
            # original owner's consumers before the value ID becomes ambiguous.
            self._shared_value_ids.add(vid)
            existing = self._hit_consumers.pop(vid, None)
            if existing is not None:
                prev = self._key_hit_consumers.get(existing[0])
                if prev is None:
                    self._key_hit_consumers[existing[0]] = existing
                else:
                    consumers = prev[3]
                    consumers.update(
                        (rid, ref)
                        for rid, ref in existing[3].items()
                        if ref() is not None
                    )
                    if len(consumers) >= prev[4]:
                        for rid in [
                            rid for rid, ref in consumers.items() if ref() is None
                        ]:
                            del consumers[rid]
                        prev[4] = max(32, len(consumers) * 2)
        self._slow_alias_count = len(self._multi_alias_slots) + len(
            self._shared_value_ids
        )

    def _on_alias_remove(self, key, value):
        slot = self._alias_slot(key)
        keys = self._slot_keys[slot]
        keys.remove(key)
        if len(keys) == 1:
            self._multi_alias_slots.discard(slot)
        elif not keys:
            del self._slot_keys[slot]
        self._key_hit_consumers.pop(key, None)
        vid = id(value)
        count = self._value_id_counts[vid] - 1
        if count:
            self._value_id_counts[vid] = count
            if count == 1:
                self._shared_value_ids.discard(vid)
        else:
            del self._value_id_counts[vid]
            self._hit_consumers.pop(vid, None)
        self._slow_alias_count = len(self._multi_alias_slots) + len(
            self._shared_value_ids
        )

    def _track_file_key(self, key, *, add: bool) -> None:
        if self._file_key_generations is None:
            return
        file_key = getattr(key, "file_key", None)
        if file_key is None:
            return
        ranks = getattr(key, "collective_ranks", None)
        owner = ranks, file_key
        if add:
            generation = next(self._next_generation)
            self._key_generations[key] = generation
            self._file_key_generations[owner] = generation
            return
        removed = self._key_generations.pop(key, None)
        if removed != self._file_key_generations.get(owner):
            return
        latest = max(
            (
                generation
                for alias, generation in self._key_generations.items()
                if getattr(alias, "collective_ranks", None) == ranks
                and alias.file_key == file_key
            ),
            default=0,
        )
        if latest:
            self._file_key_generations[owner] = latest
        else:
            self._file_key_generations.pop(owner, None)

    def _write(self, key, value):
        # Preserve write order and generations even for identical rewrites.
        existed = key in self
        if existed:
            old = super().pop(key)
        super().__setitem__(key, value)
        if self._track_aliases and (not existed or old is not value):
            if existed:
                self._on_alias_remove(key, old)
            self._on_alias_add(key, value)
        self._track_file_key(key, add=True)

    def __setitem__(self, key, value):
        self._write(key, value)
        _advance_winner_sources_generation()

    def __delitem__(self, key):
        value = super().pop(key)
        if self._track_aliases:
            self._on_alias_remove(key, value)
        self._track_file_key(key, add=False)
        _advance_winner_sources_generation()

    def __ior__(self, other):  # type: ignore[misc]
        self.update(other)
        return self

    def clear(self):
        super().clear()
        self._key_generations.clear()
        if self._track_aliases:
            self._slot_keys.clear()
            self._multi_alias_slots.clear()
            self._value_id_counts.clear()
            self._shared_value_ids.clear()
            self._hit_consumers.clear()
            self._key_hit_consumers.clear()
            self._slow_alias_count = 0
        if self._file_key_generations is not None:
            self._file_key_generations.clear()
        _advance_winner_sources_generation()

    def pop(self, *args):
        existed = bool(args) and args[0] in self
        result = super().pop(*args)
        if existed:
            if self._track_aliases:
                self._on_alias_remove(args[0], result)
            self._track_file_key(args[0], add=False)
        _advance_winner_sources_generation()
        return result

    def popitem(self):
        result = super().popitem()
        if self._track_aliases:
            self._on_alias_remove(*result)
        self._track_file_key(result[0], add=False)
        _advance_winner_sources_generation()
        return result

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self._write(key, value)
        _advance_winner_sources_generation()


@functools.cache
def _get_cublas_version() -> str:
    """Return the cuBLAS version as ``major.minor.patch`` (cached: probing
    spawns ldconfig subprocesses and the result is static per process).

    Checks sources in the same priority order as the runtime loader:
      1. LD_LIBRARY_PATH — probe the actual shared library via ctypes
         (tries cuBLAS and cuBLASLt .so variants via dynamic linker)
      2. pip package (any installed ``nvidia-cublas-*`` package)
      3. CUDA toolkit bundled with PyTorch (torch.version.cuda)

    All sources are normalized to ``major.minor.patch`` so that comparisons
    across different environments are meaningful.
    """
    import ctypes
    import ctypes.util
    import sys

    # Source 1: probe the actual loaded shared library via ctypes.
    # This respects LD_LIBRARY_PATH and reports the true runtime version.
    # We try both cuBLAS and cuBLASLt variants — whichever loads first wins.
    # Unversioned names are tried first (follow the dynamic linker);
    # ctypes.util.find_library is used as a fallback (queries ldconfig).
    if sys.platform == "win32":
        lib_specs = [("cublas.dll", "cublasGetProperty")]
    else:
        lib_specs = [
            ("libcublas.so", "cublasGetProperty"),
            ("libcublasLt.so", "cublasLtGetProperty"),
        ]
        for base, fn in (
            ("cublas", "cublasGetProperty"),
            ("cublasLt", "cublasLtGetProperty"),
        ):
            found = ctypes.util.find_library(base)
            if found:
                lib_specs.append((found, fn))
    for lib_name, fn_name in lib_specs:
        try:
            lib = ctypes.cdll.LoadLibrary(lib_name)
            fn = getattr(lib, fn_name)
            major, minor, patch = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
            fn(0, ctypes.byref(major))
            fn(1, ctypes.byref(minor))
            fn(2, ctypes.byref(patch))
            return f"{major.value}.{minor.value}.{patch.value}"
        except (OSError, AttributeError):
            continue

    # Source 2: pip-installed nvidia-cublas package.
    # Pip versions may have 4 components (e.g. 13.2.1.1); truncate to
    # major.minor.patch to align with the ctypes output.
    # Package names are discovered dynamically to avoid hardcoding CUDA versions.
    try:
        import importlib.metadata as _ilm

        cublas_pkgs = sorted(
            (
                d.metadata["Name"]
                for d in _ilm.distributions()
                if (d.metadata["Name"] or "").startswith("nvidia-cublas")
            ),
            reverse=True,
        )
        for pkg in cublas_pkgs:
            try:
                pip_ver = _ilm.version(pkg)
                parts = pip_ver.split(".")
                return ".".join(parts[:3])
            except _ilm.PackageNotFoundError:
                continue
    except (ImportError, Exception):
        pass

    # Source 3: CUDA toolkit version from PyTorch (not the cuBLAS version
    # itself, but the best we can infer when neither source 1 nor 2 works).
    cuda_ver = getattr(torch.version, "cuda", None)
    if cuda_ver:
        return f"cuda-toolkit-{cuda_ver}"

    return "unknown"


def _get_cudnn_backend_version() -> str:
    """Return the cuDNN backend version as a string, or ``"unknown"``.

    ``torch.backends.cudnn.version()`` returns ``None`` (or raises) when
    torch has not loaded cuDNN in this process — e.g. before torch's lazy
    cuDNN initialization, or in a CPU-only context.  Fall back to the
    cudnn-frontend's ``backend_version()``, which queries libcudnn directly
    without torch's lazy init (the same gate ``gemm_base`` uses).
    """
    try:
        version = torch.backends.cudnn.version()
        if version:
            return str(version)
    except Exception:
        pass
    try:
        import cudnn as _cudnn_frontend

        version = _cudnn_frontend.backend_version()
        if version:
            return str(version)
    except Exception:
        pass
    return "unknown"


def _collect_metadata() -> dict[str, str]:
    """Collect environment metadata that can affect tactic-to-kernel mappings.

    Tactics in flashinfer's autotune cache are stored as plan indices into
    cuDNN's ``policy=ALL`` plan list (or backend-internal kernel ids for
    other backends).  Anything that can shuffle that ordering must be
    captured here so ``load_configs`` rejects a cache that no longer
    matches the runtime environment.

    Specifically tracked:

        * ``flashinfer_version``  -- our own bucketing / ordering changes
        * ``cuda_version``        -- CUDA driver/runtime ABI
        * ``cublas_version``      -- cuBLAS plan availability inside cuDNN,
                                     and the cuBLASLt algorithm descriptors
                                     the cuBLAS runners use as tactics
        * ``cudnn_version``       -- cuDNN **backend** version
        * ``cudnn_frontend_version`` -- cuDNN-frontend Python wrapper
                                        version (independent of backend);
                                        plan_index ordering can change
                                        when only the frontend is updated
                                        but the backend is not
        * ``cutlass_dsl_version`` -- CuTe-DSL compiler-stack fingerprint
                                     (incl. libs variants); DSL runners'
                                     tactic spaces are tile configs
                                     compiled by this stack
        * ``gpu``                 -- device name (different SM may have
                                     different available engines)
    """
    meta: dict[str, str] = {}
    meta["flashinfer_version"] = _flashinfer_version
    meta["cuda_version"] = getattr(torch.version, "cuda", None) or "unknown"
    meta["cublas_version"] = _get_cublas_version()
    meta["cudnn_version"] = _get_cudnn_backend_version()
    try:
        # cudnn-frontend is an optional dependency; failing to import is
        # not fatal -- we just record "unknown" and let the metadata
        # check fall back to the backend-version field.
        import cudnn as _cudnn_frontend

        meta["cudnn_frontend_version"] = getattr(
            _cudnn_frontend, "__version__", "unknown"
        )
    except Exception:
        meta["cudnn_frontend_version"] = "unknown"
    try:
        # Reuse the JIT cache's fingerprint of the whole DSL stack (main
        # package + libs variants); cached, so the site-packages scan runs
        # once per process.
        from ..jit.cute_dsl_core import _get_cute_dsl_version

        meta["cutlass_dsl_version"] = _get_cute_dsl_version()
    except Exception:
        meta["cutlass_dsl_version"] = "unknown"
    try:
        meta["gpu"] = torch.cuda.get_device_name(torch.cuda.current_device())
    except Exception:
        meta["gpu"] = "unknown"
    return meta


def _classify_metadata_mismatches(
    saved_meta: dict[str, Any], current_meta: dict[str, str]
) -> tuple[dict[str, tuple[Any, str]], dict[str, tuple[Any, str]]]:
    """Split saved-vs-current metadata mismatches by severity.

    Returns ``(hard, soft)``, each mapping ``key -> (saved, current)``:

      * ``hard`` — the writer recorded a definite value that differs from
        the current environment: a genuine environment conflict.  Neither
        reading the file's configs nor overwriting the file is safe.
      * ``soft`` — the writer recorded an indeterminate value (or the key
        is missing, for files from older flashinfer versions): the configs
        cannot be trusted, but replacing the file with freshly tuned
        configs and the current environment's metadata is safe.

    A saved value of ``"*"`` is a wildcard and never mismatches.  Keys in
    ``saved_meta`` that ``current_meta`` does not track are ignored.  A
    corrupt (non-dict) ``saved_meta`` is treated as all-keys-missing: the
    file is unattributable, i.e. every mismatch is soft.
    """
    if not isinstance(saved_meta, dict):
        saved_meta = {}
    hard: dict[str, tuple[Any, str]] = {}
    soft: dict[str, tuple[Any, str]] = {}
    for key, current in current_meta.items():
        saved = saved_meta.get(key)
        if saved in (current, "*"):
            continue
        target = soft if saved in _INDETERMINATE_META_VALUES else hard
        target[key] = (saved, current)
    return hard, soft


_SOFTWARE_META_KEYS = frozenset(
    {
        "flashinfer_version",
        "cuda_version",
        "cublas_version",
        "cudnn_version",
        "cudnn_frontend_version",
        "cutlass_dsl_version",
    }
)


def _is_software_upgrade(hard: dict[str, tuple[Any, str]]) -> bool:
    """Whether a hard mismatch is the same deployment after an upgrade.

    True when only software versions differ (same GPU), at least one of them
    is newer now and none is older. Such a file can never be served again,
    so a save replaces it instead of leaving it to force a re-tune on every
    boot. A downgrade or a GPU change keeps the file (it may belong to a
    different environment sharing the path). Values that are not PEP 440
    versions (the CuTe-DSL fingerprint) do not decide the direction.
    """
    if not hard or not hard.keys() <= _SOFTWARE_META_KEYS:
        return False
    newer = False
    for saved, current in hard.values():
        try:
            saved_v, current_v = Version(str(saved)), Version(str(current))
        except InvalidVersion:
            continue
        if saved_v > current_v:
            return False
        newer = newer or saved_v < current_v
    return newer


def _format_meta_mismatches(mismatches: dict[str, tuple[Any, str]]) -> str:
    return ", ".join(
        f"{k}: saved={old} vs current={new}" for k, (old, new) in mismatches.items()
    )


def get_config_path(is_module: bool):
    """Return the module name or file path for bundled per-GPU tuning configs."""
    dev_name = torch.cuda.get_device_name(0).replace(" ", "_")
    cutlass_ver = _nvfp4_cutlass_version.replace(".", "_")
    config_name = f"v{cutlass_ver}_trtllm_fused_moe_{dev_name}"
    if is_module:
        return f"flashinfer.tuning_configs.{config_name}"
    else:
        return os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "tuning_configs",
            config_name + ".py",
        )


@dataclass(slots=True, unsafe_hash=True)
class DynamicTensorSpec:
    """
    A specification for a dynamic tensor dimension.
    Args:
        input_idx: A tuple of the indices of the input tensors.
        dim_idx: A tuple of the indices of the dimensions to tune.
            The length of input_idx and dim_idx must be the same.
            For every tensor mapped to the input_idx, their dimension mapped to the dim_idx must be the same.
        gen_tuning_buckets: A tuple of values to try or a function generating values.
        map_to_tuning_buckets: A function to map dimensions to valid values during inference.
    """

    input_idx: tuple[int, ...]
    dim_idx: tuple[int, ...]
    gen_tuning_buckets: tuple[int, ...] | Callable[[int], Iterable[int]]
    map_to_tuning_buckets: Callable[[int], int]


@dataclass(slots=True, unsafe_hash=True)
class ConstraintSpec:
    """
    A specification for a constraint on a tensor dimension.
    Args:
        input_idx: The index of the input tensor.
        dim_idx: The index of the dimension to constrain.
        infer_shape: A function to infer the shape of the dimension.
    """

    input_idx: int
    dim_idx: int
    infer_shape: Callable


@dataclass(kw_only=True, unsafe_hash=True)
class TuningConfig:
    """Configuration for autotuning.

    This class specifies all the tuning configurations for a single tuning process.
    Args:
        dynamic_tensor_specs (Tuple[DynamicTensorSpec]): Specifications for how different tensor dimensions
            should be tuned to optimize performance. Each spec defines:
            - Which input tensor dimension is dynamic
            - How to generate tuning values
            - How to map dimensions to valid values during inference

            Example:
                >>> config = TuningConfig(
                ...     dynamic_tensor_specs=(
                ...         DynamicTensorSpec(
                ...             input_idx=(0,),
                ...             dim_idx=(1,),
                ...             gen_tuning_buckets=(32, 64, 128),
                ...             map_to_tuning_buckets=lambda x: ((x + 31) // 32) * 32
                ...         ),
                ...     )
                ... )
        constraint_specs (Tuple[ConstraintSpec]): Specifications for constraints on tensor dimensions.
            Each spec defines:
            - Which input tensor dimension is constrained
            - How to infer the shape of the dimension based on other dimensions

            Example:
                >>> config = TuningConfig(
                ...     constraint_specs=(
                ...         ConstraintSpec(
                ...             input_idx=1,
                ...             dim_idx=2,
                ...             infer_shape=lambda shapes: shapes[0][0] * 2
                ...         ),
                ...     )
                ... )
        use_cold_l2_cache (bool): Whether to measure every profiled sample
            with a cold L2 cache. A buffer twice the device L2 size is written
            immediately before each sample. The flush is ordered before the
            sample's start event, so its cost is excluded from the reported
            kernel latency.
        use_cuda_graph (bool): Whether to use CUDA graph for the tuning process.
        cuda_graph_profile_replays (int): Number of CUDA graph samples per
            profiling repeat. With ``use_cold_l2_cache=False`` these are
            back-to-back replays and measure sustained execution. With
            ``use_cold_l2_cache=True`` every replay is independently preceded
            by a full L2 flush.
        profiling_repeat (int | None): Per-operation profiling repeat override.
            ``None`` uses the autotuner default. This affects measurement
            precision, not tactic compatibility or persisted cache identity.
        use_cold_l2_graph_replay (bool): Replay the captured graph once untimed
            before hot-L2 timing (cold-L2 timing always does). Requires
            ``use_cuda_graph``.
        cold_chain_launches (int): Launches per cold-L2 graph sample, each on
            its own profile-arena lane; the sample is reported per launch, so
            launch latency no longer dominates microsecond kernels. Only the
            first launch follows the flush. Part of the persisted policy.
        tensor_initializers (Tuple[Tuple[int, TensorInitializer]]): Per-input-index
            initializer closures used to synthesize profiling tensors. Each entry
            pairs an input tensor index with the closure that fills that input.
            Indices not listed fall back to a random-scaled default initializer.

            Example:
                >>> config = TuningConfig(
                ...     tensor_initializers=(
                ...         (0, autotuner_initializer_randn),
                ...         (1, autotuner_initializer_ones),
                ...     )
                ... )
        value_aware_input_indices: Input tensor positions whose contents may vary
            between profiling samples while their shapes and dtypes remain stable.
        profile_arena_input_indices: Input tensor positions assigned graph-stable
            lane views in the reusable A/B profiling arenas. Their contents are
            staged once per profile even when they are not value-aware. Shared
            read-only tensors may be omitted and retain one pointer.
        use_cuda_graph_individual_timing: When using CUDA graphs, measure each
            invocation with its own in-graph event interval and return the
            median latency. The default measures amortized sustained execution.
            Cold-L2 profiling uses a separate measurement path. This
            choice is recorded as tuning provenance because it can change the
            winner; ordinary lookup can still consume that winner.
        profile_warmup: Untimed eager calls per candidate before measurement.
            ``None`` uses the autotuner default.
        early_stop_ratio: Cold-L2 graph profiling only. After
            ``early_stop_samples`` samples, a candidate whose median exceeds
            this multiple of the fastest time measured so far in the same
            profile bucket returns that median instead of taking the remaining
            samples. Candidates near the leader are always fully sampled.
            ``None`` disables it.
        early_stop_samples: Samples taken before the early-stop check.
    """

    dynamic_tensor_specs: tuple[DynamicTensorSpec, ...] = ()
    constraint_specs: tuple[ConstraintSpec, ...] = ()
    tensor_initializers: tuple[tuple[int, TensorInitializer], ...] = ()
    use_cold_l2_cache: bool = False
    use_cuda_graph: bool = False
    cuda_graph_profile_replays: int = 1
    profiling_repeat: int | None = None
    use_cold_l2_graph_replay: bool = False
    cold_chain_launches: int = 1
    value_aware_input_indices: tuple[int, ...] = ()
    profile_arena_input_indices: tuple[int, ...] = ()
    # Optional callback invoked once per profile bucket, after dynamic
    # tensors are synthesized but before the per-tactic profile loop.
    # Receives the full list of tensors and returns a (possibly modified)
    # list. Use this to inject a deterministic, realistic distribution
    # for inputs whose default tensor_initializer would be random
    # (e.g. token_selected_experts in MoE workloads).
    inputs_pre_hook: Callable | None = None
    use_cuda_graph_individual_timing: bool = False
    profile_warmup: int | None = None
    early_stop_ratio: float | None = None
    early_stop_samples: int = 3

    def __post_init__(self) -> None:
        if self.early_stop_ratio is not None:
            # A ratio below 1 could stop the leader; zero samples has no median.
            if not self.early_stop_ratio >= 1.0:
                raise ValueError("early_stop_ratio must be at least 1")
            if (
                not isinstance(self.early_stop_samples, int)
                or self.early_stop_samples < 1
            ):
                raise ValueError("early_stop_samples must be a positive integer")
        if self.profile_warmup is not None and self.profile_warmup < 0:
            raise ValueError("profile_warmup must be non-negative")

    @property
    def uses_cold_chain(self) -> bool:
        """Whether cold-L2 samples time a multi-launch arena chain."""
        return (
            self.cold_chain_launches > 1
            and self.use_cuda_graph
            and self.use_cold_l2_cache
            and bool(self.profile_arena_input_indices or self.value_aware_input_indices)
        )

    @property
    def l2_cache_policy(self) -> str:
        """L2 measurement policy recorded in persisted profiling provenance."""
        if not self.use_cold_l2_cache:
            return "hot"
        if self.uses_cold_chain:
            return f"cold-chain:{self.cold_chain_launches}"
        return "cold"


class ValueProfileArena:
    """Own two graph-stable profiling arenas for selected tensor inputs.

    Each A/B allocation is larger than twice the device L2 size. Tensor views
    for one logical invocation occupy a lane within each allocation, while
    tensor inputs not assigned to the arena continue to alias the caller's
    objects. Value awareness and arena placement are separate declarations:
    stable-value activations, outputs, and workspaces can cycle lane addresses
    while shared read-only model tensors retain one pointer. The same arena is
    shared by every tactic in one optimization profile so candidates see
    identical contents and address order.
    """

    _ALIGNMENT_BYTES = 256

    def __init__(
        self,
        inputs: list[Any],
        arena_input_indices: tuple[int, ...],
        num_ring_lanes: int,
        l2_cache_size_bytes: int,
    ) -> None:
        """Allocate and populate the two arenas from one logical input sample."""
        if num_ring_lanes <= 0:
            raise ValueError("num_ring_lanes must be positive")
        if not arena_input_indices:
            raise ValueError("at least one profile-arena input index is required")

        unique_indices = tuple(dict.fromkeys(arena_input_indices))
        if len(unique_indices) != len(arena_input_indices):
            raise ValueError("profile-arena input indices must be unique")

        self._base_inputs = list(inputs)
        self._input_indices = unique_indices
        self._num_ring_lanes = num_ring_lanes
        self._slot_layout: list[
            tuple[int, int, torch.dtype, tuple[int, ...], tuple[int, ...]]
        ] = []

        lane_payload_bytes = 0
        device: torch.device | None = None
        for input_index in self._input_indices:
            if input_index < 0 or input_index >= len(inputs):
                raise IndexError(f"profile-arena input index {input_index} is invalid")
            tensor = inputs[input_index]
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"profile-arena input {input_index} must be a torch.Tensor"
                )
            if not tensor.is_cuda:
                raise ValueError(f"profile-arena input {input_index} must be on CUDA")
            if not self.is_non_overlapping(tensor):
                raise ValueError(
                    f"profile-arena input {input_index} must be non-overlapping"
                )
            if device is None:
                device = tensor.device
            elif tensor.device != device:
                raise ValueError("all profile-arena inputs must use one CUDA device")

            lane_payload_bytes = self._align(lane_payload_bytes)
            tensor_bytes = self.span_bytes(tensor)
            self._slot_layout.append(
                (
                    input_index,
                    lane_payload_bytes,
                    tensor.dtype,
                    tuple(tensor.shape),
                    tuple(tensor.stride()),
                )
            )
            lane_payload_bytes += tensor_bytes

        if lane_payload_bytes == 0:
            raise ValueError("profile-arena inputs must contain at least one element")
        assert device is not None

        minimum_arena_bytes = 2 * l2_cache_size_bytes + self._ALIGNMENT_BYTES
        self._lane_stride_bytes = self._align(
            max(
                lane_payload_bytes,
                (minimum_arena_bytes + num_ring_lanes - 1) // num_ring_lanes,
            )
        )
        arena_bytes = self._lane_stride_bytes * num_ring_lanes
        self._arenas = (
            torch.empty(arena_bytes, dtype=torch.uint8, device=device),
            torch.empty(arena_bytes, dtype=torch.uint8, device=device),
        )
        self._lane_inputs = tuple(
            tuple(self._make_lane_inputs(arena, lane) for lane in range(num_ring_lanes))
            for arena in self._arenas
        )
        self.stage(inputs)

    @staticmethod
    def is_non_overlapping(tensor: torch.Tensor) -> bool:
        """Whether no two elements of ``tensor`` share memory (gaps allowed)."""
        extent = 1
        for stride, size in sorted(
            (stride, size)
            for stride, size in zip(tensor.stride(), tensor.shape, strict=True)
            if size > 1
        ):
            if stride < extent:
                return False
            extent += stride * (size - 1)
        return True

    @staticmethod
    def span_bytes(tensor: torch.Tensor) -> int:
        """Bytes from the first to the last element, gaps included."""
        if tensor.numel() == 0:
            return 0
        last = sum(
            stride * (size - 1)
            for stride, size in zip(tensor.stride(), tensor.shape, strict=True)
        )
        return (last + 1) * tensor.element_size()

    @classmethod
    def _align(cls, value: int) -> int:
        """Round a byte count up to the arena alignment."""
        return (
            (value + cls._ALIGNMENT_BYTES - 1)
            // cls._ALIGNMENT_BYTES
            * cls._ALIGNMENT_BYTES
        )

    def _make_lane_inputs(self, arena: torch.Tensor, lane: int) -> list[Any]:
        """Create one full logical input list backed by a selected arena lane."""
        lane_inputs = list(self._base_inputs)
        lane_offset = lane * self._lane_stride_bytes
        for input_index, slot_offset, dtype, shape, stride in self._slot_layout:
            template = self._base_inputs[input_index]
            assert isinstance(template, torch.Tensor)
            byte_view = arena.narrow(
                0, lane_offset + slot_offset, self.span_bytes(template)
            )
            lane_inputs[input_index] = byte_view.view(dtype).as_strided(shape, stride)
        return lane_inputs

    def stage(self, inputs: list[Any]) -> None:
        """Copy one content sample into every A/B lane outside timed execution."""
        for arena_lanes in self._lane_inputs:
            for lane_inputs in arena_lanes:
                for input_index in self._input_indices:
                    source = inputs[input_index]
                    destination = lane_inputs[input_index]
                    assert isinstance(source, torch.Tensor)
                    assert isinstance(destination, torch.Tensor)
                    if (
                        source.shape != destination.shape
                        or source.dtype != destination.dtype
                    ):
                        raise ValueError(
                            f"profile-arena input {input_index} changed shape or dtype"
                        )
                    destination.copy_(source)

    def inputs_for_iteration(self, iteration: int) -> list[Any]:
        """Return A/B-alternating inputs and cycle lanes by invocation index."""
        arena_index = iteration % 2
        lane_index = (iteration // 2) % self._num_ring_lanes
        return self._lane_inputs[arena_index][lane_index]

    def iteration_inputs(self, num_iterations: int) -> list[list[Any]]:
        """Return the exact ordered logical inputs for requested invocations."""
        if num_iterations <= 0:
            raise ValueError("num_iterations must be positive")
        return [self.inputs_for_iteration(i) for i in range(num_iterations)]

    @property
    def arena_size_bytes(self) -> int:
        """Return the byte capacity of each independent A/B arena."""
        return self._arenas[0].numel()


@dataclass(frozen=True)
class StaticDim:
    val: int


@dataclass(frozen=True)
class DynamicDim:
    """Range of one dimension"""

    min: int
    opt: int
    max: int


Dim = DynamicDim | StaticDim


def _get_opt(dim: Dim) -> int:
    if isinstance(dim, DynamicDim):
        return dim.opt
    else:
        return dim.val


@dataclass
class OptimizationProfile:
    """Ranges of all tensors, all dimension"""

    shapes: list[list[Dim]]
    tensor_initializers: list[TensorInitializer | None]

    def get_hash_key(self):
        return self.get_opt_shapes()

    def get_opt_shapes(self) -> tuple[tuple[int, ...], ...]:
        """Only the opt shapes are considered as hash key"""
        return tuple(tuple(_get_opt(d) for d in t) for t in self.shapes)


_DEFAULT_MAX_CANDIDATES = 16
_TACTIC_OVERRIDES_KEY = "overrides"
_TACTIC_OVERRIDE_ENTRY_KEYS = frozenset({"op", "runner", "tactic", "profile", "extras"})
_SAVED_CONFIG_RESERVED_KEYS = frozenset(
    {_METADATA_KEY, _CACHE_GENERATION_KEY, _NAMESPACED_RECORDS_KEY}
)


def _is_legacy_cudnn_int_tactic(runner_name: str, tactic: Any) -> bool:
    return (
        runner_name.startswith("Cudnn")
        and isinstance(tactic, int)
        and not isinstance(tactic, bool)
        and tactic >= 0
    )


def _parse_saved_config_entries(
    configs: Mapping[str, Any],
    *,
    strict: bool = False,
) -> tuple[dict[str, tuple[str, Any, Any]], int]:
    """Parse ``save_configs()``-format ``file_key -> [runner, tactic, ...]`` entries.

    Shared by :meth:`AutoTuner.load_configs` and declarative tactic overrides so
    the serialized cache-file entry format is defined in one place. Returns
    ``(entries, skipped_legacy_cudnn_count)`` where each entry value is
    ``(runner_name, tactic, raw_value)``.
    """
    entries: dict[str, tuple[str, Any, Any]] = {}
    skipped_legacy = 0
    for key, value in configs.items():
        if key in _SAVED_CONFIG_RESERVED_KEYS:
            continue
        if strict and (
            not isinstance(key, str)
            or not key
            or not isinstance(value, (list, tuple))
            or len(value) < 2
            or not isinstance(value[0], str)
            or not value[0]
            or value[1] is None
        ):
            raise ValueError(
                f"invalid tactic override entry for key {key!r}: expected "
                "[runner_name, tactic, ...]"
            )
        runner_name = value[0]
        tactic = _json_to_tactic(value[1])
        if _is_legacy_cudnn_int_tactic(runner_name, tactic):
            skipped_legacy += 1
            continue
        entries[key] = (runner_name, tactic, value)
    return entries, skipped_legacy


@dataclass(frozen=True)
class _TacticOverrideTable:
    """Immutable, validated table of declarative tactic overrides.

    Within a single table, lookup proceeds in descending specificity:
      1. ``exact_file_keys``: ``file_key -> (runner_name, tactic)``
         (exact ``save_configs()`` cache-file keys)
      2. ``exact_rules``: ``(op, runner, profile, extras_str) -> tactic``
      3. ``profile_rules``: ``(op, runner, profile) -> tactic``
      4. ``op_runner_rules``: ``(op, runner) -> tactic``

    Across multiple active tables, tables are searched innermost-first
    (``autotune(tactic_overrides=...)`` before ``FLASHINFER_TACTIC_OVERRIDES``)
    before ordering by specificity within each table.
    """

    exact_file_keys: Mapping[str, tuple[str, Any]]
    exact_rules: Mapping[tuple[str, str, tuple[tuple[int, ...], ...], str], Any]
    profile_rules: Mapping[tuple[str, str, tuple[tuple[int, ...], ...]], Any]
    op_runner_rules: Mapping[tuple[str, str], Any]
    runner_names: frozenset[str]
    source: str

    def __len__(self) -> int:
        return (
            len(self.exact_file_keys)
            + len(self.exact_rules)
            + len(self.profile_rules)
            + len(self.op_runner_rules)
        )


def _normalize_override_profile(
    raw_profile: Any, entry_idx: int
) -> tuple[tuple[int, ...], ...] | None:
    """Validate and normalize a declarative override's ``profile`` field."""
    if raw_profile is None or raw_profile == "*":
        return None
    if not isinstance(raw_profile, (list, tuple)) or not raw_profile:
        raise ValueError(
            f"tactic override entry {entry_idx}: 'profile' must be a non-empty "
            "list of integer shape lists, null, or '*'"
        )
    normalized: list[tuple[int, ...]] = []
    for shape in raw_profile:
        if not isinstance(shape, (list, tuple)) or any(
            isinstance(d, bool) or not isinstance(d, int) for d in shape
        ):
            raise ValueError(
                f"tactic override entry {entry_idx}: each shape in 'profile' "
                "must be a list of integers"
            )
        normalized.append(tuple(shape))
    return tuple(normalized)


def _parse_tactic_overrides(
    source: str | os.PathLike[str] | Mapping[str, Any],
) -> _TacticOverrideTable | None:
    """Parse and validate declarative tactic overrides from a path or mapping.

    Reuses :func:`_parse_saved_config_entries` for exact ``save_configs()`` keys
    and parses an optional ``"overrides"`` list of broad or profile-scoped rules.
    Returns ``None`` if ``_metadata`` is present and explicitly mismatches the
    current environment (after logging a warning).
    """
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        source_label = path
    elif isinstance(source, Mapping):
        data = dict(source)
        source_label = "<mapping>"
    else:
        raise TypeError(
            "tactic_overrides must be a file path or mapping, "
            f"got {type(source).__name__}"
        )

    if not isinstance(data, dict):
        raise ValueError("tactic overrides payload must be a JSON object")

    if _METADATA_KEY in data:
        saved_meta = data[_METADATA_KEY]
        if not isinstance(saved_meta, Mapping):
            raise ValueError("tactic overrides '_metadata' must be a JSON object")
        current_meta = _collect_metadata()
        mismatches = {
            key: (saved, current_meta[key])
            for key, saved in saved_meta.items()
            if key in current_meta and saved not in (current_meta[key], "*")
        }
        if mismatches:
            logger.warning(
                f"[Autotuner]: Tactic overrides from {source_label} were "
                f"created for a different environment "
                f"({_format_meta_mismatches(mismatches)}). Ignoring overrides."
            )
            return None

    exact_rules: dict[tuple[str, str, tuple[tuple[int, ...], ...], str], Any] = {}
    profile_rules: dict[tuple[str, str, tuple[tuple[int, ...], ...]], Any] = {}
    op_runner_rules: dict[tuple[str, str], Any] = {}
    runner_names: set[str] = set()
    skipped_legacy_cudnn_tactics = 0

    raw_overrides = data.pop(_TACTIC_OVERRIDES_KEY, None)
    if raw_overrides is not None:
        if not isinstance(raw_overrides, (list, tuple)):
            raise ValueError("tactic overrides 'overrides' must be a list of objects")
        for idx, entry in enumerate(raw_overrides):
            if not isinstance(entry, Mapping):
                raise ValueError(f"tactic override entry {idx} must be a JSON object")
            unknown_keys = set(entry.keys()) - _TACTIC_OVERRIDE_ENTRY_KEYS
            if unknown_keys:
                raise ValueError(
                    f"tactic override entry {idx} has unknown key(s): "
                    f"{sorted(unknown_keys)}"
                )
            op = entry.get("op")
            runner = entry.get("runner")
            if not isinstance(op, str) or not op:
                raise ValueError(
                    f"tactic override entry {idx}: 'op' must be a non-empty string"
                )
            if not isinstance(runner, str) or not runner:
                raise ValueError(
                    f"tactic override entry {idx}: 'runner' must be a non-empty string"
                )
            if "tactic" not in entry or entry["tactic"] is None:
                raise ValueError(
                    f"tactic override entry {idx}: 'tactic' is required and cannot be null"
                )
            tactic = _json_to_tactic(entry["tactic"])
            profile = _normalize_override_profile(entry.get("profile"), idx)
            raw_extras = entry.get("extras")
            if raw_extras is None or raw_extras == "*":
                extras: str | None = None
            elif isinstance(raw_extras, str):
                extras = raw_extras
            else:
                raise ValueError(
                    f"tactic override entry {idx}: 'extras' must be a string, "
                    "null, or '*'"
                )
            if profile is None and extras is not None:
                raise ValueError(
                    f"tactic override entry {idx}: 'extras' requires 'profile'"
                )
            if _is_legacy_cudnn_int_tactic(runner, tactic):
                skipped_legacy_cudnn_tactics += 1
                continue

            runner_names.add(runner)
            if profile is not None and extras is not None:
                exact_rules[(op, runner, profile, extras)] = tactic
            elif profile is not None:
                profile_rules[(op, runner, profile)] = tactic
            else:
                op_runner_rules[(op, runner)] = tactic

    parsed_exact, skipped_exact = _parse_saved_config_entries(data, strict=True)
    skipped_legacy_cudnn_tactics += skipped_exact
    exact_file_keys = {
        key: (runner_name, tactic)
        for key, (runner_name, tactic, _) in parsed_exact.items()
    }
    runner_names.update(runner_name for runner_name, _ in exact_file_keys.values())

    if skipped_legacy_cudnn_tactics:
        logger.warning(
            f"[Autotuner]: Skipped {skipped_legacy_cudnn_tactics} legacy "
            f"cuDNN tactic override(s) using integer plan-index tactics "
            f"from {source_label}."
        )

    return _TacticOverrideTable(
        exact_file_keys=exact_file_keys,
        exact_rules=exact_rules,
        profile_rules=profile_rules,
        op_runner_rules=op_runner_rules,
        runner_names=frozenset(runner_names),
        source=source_label,
    )


def _iter_tactic_override_candidates(
    table: _TacticOverrideTable,
    runner_keys: list[tuple[int, "ProfilingCacheKey"]],
    legacy_runner_keys: Sequence[tuple[int, "ProfilingCacheKey"]] = (),
) -> Iterable[tuple[int, "ProfilingCacheKey", Any, bool]]:
    """Yield ``(r_id, cache_key, tactic, is_legacy)`` matches in descending specificity."""
    if table.exact_file_keys:
        for is_legacy, keys in ((False, runner_keys), (True, legacy_runner_keys)):
            for r_id, cache_key in keys:
                entry = table.exact_file_keys.get(cache_key.file_key)
                if entry is not None and entry[0] == cache_key.runner_class_name:
                    yield r_id, cache_key, entry[1], is_legacy
    if table.exact_rules:
        for is_legacy, keys in ((False, runner_keys), (True, legacy_runner_keys)):
            for r_id, cache_key in keys:
                key4 = (
                    cache_key.custom_op,
                    cache_key.runner_class_name,
                    cache_key.nearest_profile,
                    str(cache_key.extras),
                )
                if key4 in table.exact_rules:
                    yield r_id, cache_key, table.exact_rules[key4], is_legacy
    if table.profile_rules:
        for r_id, cache_key in runner_keys:
            key3 = (
                cache_key.custom_op,
                cache_key.runner_class_name,
                cache_key.nearest_profile,
            )
            if key3 in table.profile_rules:
                yield r_id, cache_key, table.profile_rules[key3], False
    if table.op_runner_rules:
        for r_id, cache_key in runner_keys:
            key2 = (cache_key.custom_op, cache_key.runner_class_name)
            if key2 in table.op_runner_rules:
                yield r_id, cache_key, table.op_runner_rules[key2], False


def autotune_max_candidates() -> int | None:
    """Candidates profiled per (shape, bucket), summed over one call's runners.

    Checks any active ``autotune(max_candidates=...)`` context on the current
    thread first, then falls back to ``FLASHINFER_AUTOTUNE_MAX_CANDIDATES``
    (default 16). ``0`` requests full search and returns ``None``. Only runners
    that implement ``TunableRunner.rank_tactics_heuristic`` are truncated;
    backends with their own budget should also honor ``None``.
    """
    tuner = AutoTuner._instance
    if tuner is not None:
        stack = getattr(tuner._override_local, "max_candidates_stack", None)
        if stack and stack[-1] is not None:
            return stack[-1] or None
    budget = int(
        os.environ.get(
            "FLASHINFER_AUTOTUNE_MAX_CANDIDATES", str(_DEFAULT_MAX_CANDIDATES)
        )
    )
    if budget < 0:
        raise ValueError("FLASHINFER_AUTOTUNE_MAX_CANDIDATES must be nonnegative")
    return budget or None


def _apply_candidate_budget(
    runner: "TunableRunner",
    inputs: list[torch.Tensor],
    profile: "OptimizationProfile",
    tactics: list[Any],
    num_runners: int,
) -> list[Any]:
    budget = autotune_max_candidates()
    if budget is None or not tactics:
        return tactics
    share = -(-budget // max(num_runners, 1))
    if len(tactics) <= share:
        return tactics
    ranked = runner.rank_tactics_heuristic(inputs, profile, list(tactics))
    if ranked is None:
        return tactics
    kept = list(ranked[:share])
    if -1 in tactics and -1 not in kept:
        kept.append(-1)
    return kept


class TunableRunner(ABC):
    # Some runners signal retryable discovery failures with an empty list.
    _retry_empty_tactics = False
    collective_ranks: tuple[int, ...] | None = None

    @abstractmethod
    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile
    ) -> list[Any]:
        """One tactic corresponding to one cuda kernel normally, but how to interpret the meaning
        of tactic is pure internal details of the runner.

        The autotuner will just pass the tactic value to the forward w/o any knowledge on what the tactic
        means.

        tactic==-1 has special meaning, means the fallback kernel which should be able to implement any shapes
        This fallback tactic is needed for 2 reasons:
            * when the autotuner cannot find a valid tactic in it's cache.
            * in eager mode, w/o autotuning the custom op should have at least one kernel, which makes the autotuning
              process an optional process, such that user can opt out.

        We choose not to have a standalone can_implement function, the tactics returned by get_valid_tactics should return
        valid kernel for these given input tensors.
        """
        return [-1]

    def rank_tactics_heuristic(
        self,
        inputs: list[torch.Tensor],
        profile: OptimizationProfile,
        tactics: list[Any],
    ) -> list[Any] | None:
        """Optionally order ``tactics`` best-first by a heuristic, without timing.

        ``None`` (the default) profiles every tactic. A list opts the runner
        into the candidate budget (``autotune_max_candidates``): the autotuner
        profiles only its first ``ceil(budget / number of runners)`` entries,
        plus ``-1`` when it is among ``tactics``. Entries must come from
        ``tactics``, and the order must be deterministic across tuning ranks.
        """
        return None

    def get_cache_key_extras(self, inputs: list[torch.Tensor]) -> tuple[Any, ...]:
        """Return extra values to include in the autotune cache key.

        Override this method to differentiate cache entries that share the same
        input shapes but differ in other properties (e.g. output dtype).
        The returned tuple must be hashable.

        Returned values must be synthesis-invariant: the same tuple must
        be produced for the caller's real inputs and for tensors the
        autotuner would synthesize for the same profile (i.e., depend only
        on dtype, is-None flags, or scalar-argument values -- not on
        per-tensor content).

        Persisted keys stringify ``extras`` and omit ``runner_hash``. Use
        cross-process-stable values and include every configuration the file
        cache must distinguish.
        """
        return ()

    def get_tactic_identity(self, inputs: list[torch.Tensor], tactic: Any) -> Any:
        """Return a cross-rank algorithm identity, excluding local execution state."""
        return tactic

    def can_batch_cache_lookups(self) -> bool:
        """Whether grouped tuning may probe several in-memory hits ahead.

        Opt in only when the cache key, validation, resolution and identity
        hooks are repeatable, side-effect free and cannot enter nested tuning
        or collectives. A peer's miss can cause every lookup to run again.
        """
        return False

    def can_resolve_tactic(self, inputs, tactic) -> bool:
        """Whether this runner can remap a cached tactic to a local descriptor.

        The default preserves the legacy identity implementation, whose
        persisted tactics are already local execution tactics.
        """
        return False

    def get_tactic_selection_identity(self, inputs, selection, selection_kind):
        """Return identities using the shape declared by the selection producer.

        A tactic is opaque: in particular, a tuple or list can itself be a
        composite/grouped tactic, so its value cannot determine its container role.
        """
        if selection_kind == "winner":
            runner_id, runner_name, tactic = selection
            return runner_id, runner_name, self.get_tactic_identity(inputs, tactic)
        if selection_kind == "candidates":
            tactics, retry = selection
            return [self.get_tactic_identity(inputs, t) for t in tactics], retry
        if selection_kind == "ranking":
            runner_name, k, tactics = selection
            return (
                runner_name,
                k,
                [self.get_tactic_identity(inputs, t) for t in tactics],
            )
        if selection_kind == "tactic":
            return self.get_tactic_identity(inputs, selection)
        raise ValueError(f"Unknown autotuner selection kind: {selection_kind!r}")

    def resolve_tactic(self, inputs, tactic):
        """Resolve an agreed algorithm identity to a local execution tactic."""
        return tactic

    def resolve_tactic_for_profile(self, inputs, tactic, profile):
        """Resolve a cached tactic using the profile that produced its key.

        Most runners can use the caller's inputs directly.  Runners whose
        descriptor pool depends on a bucketed shape override this hook so a
        lookup for a nearby profile does not resolve against the runtime shape.
        """
        return self.resolve_tactic(inputs, tactic)

    def get_tactic_cache_key(
        self, inputs: list[torch.Tensor]
    ) -> tuple[Any, ...] | None:
        """Optionally identify the tactic pool for tuning-cache reuse.

        Return a cheap, hashable, cross-process-stable signature that changes
        when tactics become available under the same runner identity. Like
        cache-key extras, it must be invariant under input synthesis. Do not
        build plans, profile, enumerate tactics, or launch GPU work here: this
        runs before preparation, including on warm tuning hits and during a
        CUDA Graph capture inside ``autotune(True)``. Lookups outside tuning
        never call it. Coverage records persist the signature as text:
        frozensets are written in a canonical order, and other values must
        have a ``str()`` that is stable across processes.
        Coverage keeps the signature read before tactic enumeration, so
        preparation that changes it leads to a retune on the next pass.

        ``None`` preserves the existing assumption that the runner identity
        determines its tactic pool. A changed signature requires retuning,
        including for a single runner, without invalidating serving lookups.
        ``rank_tactics(k > 1)`` also re-ranks a shortlist when it changes.
        """
        return None

    def precompile_tactics(
        self,
        inputs: List[torch.Tensor],
        tactics: List[Any],
        profile: OptimizationProfile,
        **kwargs,
    ) -> bool:
        """Optionally perform compile-only work for all tactics before profiling.

        Returns ``True`` when the runner handled all needed preparation itself.
        Returning ``False`` keeps the legacy autotuner behavior of calling
        ``forward(..., tactic=-1, do_preparation=True)`` once before profiling.
        """
        return False

    def schedule_precompile(
        self,
        inputs: List[torch.Tensor],
        profiles: List[OptimizationProfile],
        tactic_filter: Callable[["TunableRunner", List[Any]], List[Any]],
    ) -> None:
        """Optionally start compile-only work for ``profiles`` in the background.

        Called once per tuning call, before the first profile that misses the
        cache is profiled, with that profile and the ones after it. ``inputs``
        are the caller's inputs, not synthesized ones; ``tactic_filter(runner,
        tactics)`` drops the tactics the autotuner would not profile (the
        tactics blocklist). It must not block on the compilation, launch GPU
        work or change what ``get_valid_tactics`` returns;
        ``precompile_tactics`` still runs for every profiled profile.
        """
        return None

    def __call__(self, inputs, **kwargs):
        return self.forward(inputs, **kwargs)

    @abstractmethod
    def forward(
        self,
        inputs: list[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs,  # all others are keyword args only
    ) -> Any:
        """Forward pass for tunable runners.

        Args:
            inputs: List of input tensors (position-only argument)
            tactic: Integer ID specifying which implementation tactic to use.
                   -1 (default) represents the fallback tactic that must be implemented
                   to handle any input shapes when autotuning is disabled.
            do_preparation: When True, allows one-time setup operations to be performed
                          before tactic evaluation begins. These operations are excluded
                          from the performance measurements during autotuning. Notice that
                          anything prepared in this phase should be persistent in the forward
                          and can be accessed by the following forward calls.

        Returns:
            Any: Output of the forward pass

        """
        raise NotImplementedError

    def __hash__(self) -> int:
        # Subclasses may carry unhashable instance attributes (e.g. _algo_cache
        # dicts added by GEMM runners). Skip *_cache fields entirely and fall
        # back to id() for any remaining unhashable values.
        hashable_vals: list[Any] = []
        for k, v in self.__dict__.items():
            if k.endswith("_cache"):
                continue
            try:
                hash(v)
                hashable_vals.append(v)
            except TypeError:
                hashable_vals.append(id(v))
        return hash(tuple(hashable_vals))


_MOE_SEARCH_STRATEGIES = ("exhaustive", "factorized")


def _default_moe_search_strategy() -> str:
    """Strategy outside any ``autotune(moe_search_strategy=...)`` context."""
    value = os.getenv("FLASHINFER_MOE_SEARCH_STRATEGY", "factorized").strip().lower()
    if value not in _MOE_SEARCH_STRATEGIES:
        raise ValueError(
            "FLASHINFER_MOE_SEARCH_STRATEGY must be 'exhaustive' or 'factorized', "
            f"got {value!r}"
        )
    return value


def _log_cold_cache_hint(location: str) -> None:
    """Say once per location that tuning starts empty and what to persist."""
    from flashinfer.jit import env as jit_env

    logger.info_once(
        "[Autotuner]: No tuned configs at %s; autotuning starts from scratch. "
        "To skip this on the next fresh machine or container, persist that "
        "location and the FlashInfer cache directory %s (moved by "
        "FLASHINFER_WORKSPACE_BASE). Serving engines keep further compile "
        "caches; see their docs.",
        location,
        str(jit_env.FLASHINFER_CACHE_DIR),
    )


def _warn_v1_cache_file(api: str) -> None:
    """Point the caller of a v1 cache-file *api* to the managed v2 store."""
    _warn_from_external_caller(
        f"{api} is deprecated: it uses the v1 autotune cache file, which "
        "supports only one writer. Use flashinfer.autotune_v2() instead; see "
        "'Moving from a v1 Cache File to v2' in docs/autotuning.rst.",
        DeprecationWarning,
    )


@contextlib.contextmanager
def autotune(
    tune_mode: bool = True,
    cache: str | None = None,
    tuning_buckets: tuple[int, ...] | None = None,
    round_up: bool | None = None,
    skip_ops: str | set[str] | None = None,
    cuda_graph_profile_replays: int | None = None,
    tie_tolerance: float | None = None,
    *,
    moe_search_strategy: str | None = None,
    max_candidates: int | None = None,
    tactic_overrides: str | os.PathLike[str] | Mapping[str, Any] | None = None,
):
    """Context manager for autotuning with optional file-based caching.

    Controls how FlashInfer profiles and selects the best kernel implementation
    for each operation.  When ``tune_mode=True``, uncovered shapes are profiled
    on the fly; when ``False``, only previously cached results are used.

    Compile workers requested by an operation are created lazily and shared
    across nested tuning contexts. They are released when the outermost
    tuning-enabled context exits, including when tuning raises an exception.

    .. note::
        The ``cache`` parameter is **deprecated**; use
        :func:`flashinfer.autotune_v2`, whose managed store supports
        concurrent writers. Only one process at a time may write a v1 cache
        file; concurrent readers are supported. Namespaced product records
        reject a changed on-disk generation instead of losing either writer's
        update. Ordinary tactic records keep their historical merge
        behavior, except that an entry loaded from the file does not
        overwrite one another writer saved there since.

    Args:
        tune_mode: If ``True``, profile uncovered shapes during execution.
            If ``False``, only use cached/loaded configs (no profiling).
        cache: Deprecated. Optional path to a JSON config file.
            On entry, configs are loaded from this file (if it exists) and
            added to those already loaded in this process; for a key
            present in several files, the file loaded last wins. Entries
            for the same workload stored under different runner classes
            are distinct keys, so between them the caller's runner order
            decides, as with ``load_configs()``.
            On exit, configs are saved back to this file (only when
            ``tune_mode=True``).
        tuning_buckets: Optional sequence of integer measurement points.
            When provided, replaces the default power-of-2 buckets for all
            operations within this context.  For example,
            ``tuning_buckets=(64, 128, 256, 512, 1024)`` profiles exactly
            those batch sizes.  Duplicates are removed and values are sorted
            automatically.  Must contain **at least one** value when provided;
            pass ``None`` (or omit) to inherit the current buckets.

            The override applies only while this context is active, at
            tuning time and at lookup time alike; see *Bucket scope* below.

            **Selecting buckets** -- more buckets give finer-grained profiling
            (better peak performance) at the cost of longer tuning time; fewer
            buckets make tuning faster but coarser.  When the set of possible
            runtime sizes is known in advance (e.g. vLLM knows which batch
            sizes will appear), passing those exact sizes yields the best
            results.  Focus on the size range that matters most for your
            workload: for latency-sensitive inference, add more small sizes;
            for throughput-oriented serving, cover the larger range.

        round_up: Controls how runtime sizes map to profiled buckets.

            * ``None`` (default) -- inherit from enclosing ``autotune()``
              context, or ``False`` if there is none.
            * ``False`` -- round **down** to the largest bucket <= the
              runtime size (floor semantics, the historical default).
            * ``True`` -- round **up** to the smallest bucket >= the runtime
              size (ceil semantics).

            For example, with buckets ``(128, 256, 512)`` and a runtime batch
            of 200: ``round_up=False`` selects 128 while ``round_up=True``
            selects 256.  Rounding up can improve performance when the best
            kernel for a larger bucket also performs well at nearby smaller
            sizes (see the PR discussion for benchmark data on cuDNN plans).
            Like ``tuning_buckets``, the setting applies only while this
            context is active.

        skip_ops: Optional set of ``custom_op`` names to exclude from
            autotuning.  Operations whose ``custom_op`` string matches an
            entry in this set will skip profiling entirely and use their
            fallback (heuristic) tactic instead.  This is useful when a
            framework runs a single dummy forward pass inside
            ``autotune()`` but wants to avoid the compilation cost of
            autotuning specific ops whose heuristics are already
            near-optimal.  For example,
            ``skip_ops={"fp4_gemm"}`` skips autotuning for ``mm_fp4``
            while still tuning MoE and other operations.
            Nested contexts **union** their skip sets: an inner
            ``autotune(skip_ops={"B"})`` inside an outer
            ``autotune(skip_ops={"A"})`` skips both ``"A"`` and ``"B"``.
            Common op names: ``"fp4_gemm"``, ``"bf16_gemm"``,
            ``"bf16_gemm_pdl"``, ``"fp8_gemm"``, ``"mxfp8_gemm"``.
        cuda_graph_profile_replays: Number of CUDA graph samples per profiling
            repeat. Operations configured for hot L2 use back-to-back replays;
            operations configured with ``use_cold_l2_cache=True`` flush L2
            before every replay. ``None`` inherits the enclosing context or
            each operation's ``TuningConfig`` value.
        tie_tolerance: Relative time difference, in ``[0, 1)``, within which
            tactics count as tied with the fastest. ``0`` (the default) keeps
            the fastest measured tactic, which can differ from process to
            process when several measure within timing noise. A positive value
            re-times the tied tactics enumerated before the fastest (at most
            four) and keeps the first that stays within the tolerance, so
            separate processes pick the same tactic more often; the kept
            tactic can measure up to ``tie_tolerance`` slower. ``None``
            inherits the enclosing context. Not part of the cache identity.
        moe_search_strategy: Strategy for uncached ordinary MoE searches only.
            ``None`` inherits an enclosing context, defaulting to
            ``FLASHINFER_MOE_SEARCH_STRATEGY`` (``"factorized"`` unless set).
            ``"factorized"`` runs a bounded FC1/FC2 coordinate search;
            ``"exhaustive"`` profiles every legal pair. Runners without
            factorization metadata always search exhaustively. Existing cached tactic entries remain valid under either
            strategy. All distributed tuning participants must set the same
            strategy.
        max_candidates: Optional candidate budget per ``(shape, bucket)``,
            summed over the runners of one call. Overrides
            ``FLASHINFER_AUTOTUNE_MAX_CANDIDATES`` within this context.
            ``None`` inherits an enclosing context or the environment variable
            (default ``16``); ``0`` removes the candidate cap and records
            ``("candidate_search", "full")`` provenance so shortlisted entries
            are retuned. Exhaustive MoE search also requires
            ``moe_search_strategy="exhaustive"``. Only runners implementing
            :meth:`TunableRunner.rank_tactics_heuristic` are truncated.
        tactic_overrides: Optional path to a JSON override file or an
            in-memory mapping pinning specific ``(op, runner[, profile])``
            tactics within this context. Accepts both ``save_configs()``-style
            exact cache keys and a declarative ``"overrides"`` list. Pinned
            tactics take precedence over caches and skip profiling during
            ``tune_mode=True``, while still respecting the tactics blocklist
            and runner revalidation. Overrides are never written to ``cache``.

    Raises:
        ValueError: If ``tuning_buckets`` is provided but empty.
        ValueError: If ``cuda_graph_profile_replays`` is less than one.
        ValueError: If ``tie_tolerance`` is negative or at least one.
        ValueError: If ``moe_search_strategy`` is not a supported strategy.
        ValueError: If ``max_candidates`` is negative or not an integer.
        ValueError: If ``tactic_overrides`` fails schema validation.

    .. rubric:: Edge-case behaviour

    **Empty buckets** -- ``autotune(tuning_buckets=())`` raises
    :class:`ValueError` immediately.

    **Unsupported sizes** -- Sizes that a kernel cannot handle are filtered
    out during profiling (``get_valid_tactics``).  If a tactic still fails at
    runtime the error is caught, a warning is logged, and that tactic is
    skipped, unless the failure leaves the CUDA context unusable (an illegal
    memory access, a device-side assert): then tuning raises an error naming
    the op, runner, tactic and input shapes.  At inference time,
    ``map_to_tuning_buckets`` maps the runtime size to the nearest profiled
    bucket, so an unsupported raw size never reaches the kernel directly.

    **Round-up beyond the largest bucket** -- When ``round_up=True`` and the
    runtime size exceeds every bucket, the value is clamped to the largest
    bucket (see :func:`~flashinfer.fused_moe.utils.round_to_nearest_bucket`).

    **Nested / sequential contexts** -- Overrides are managed on a per-thread
    stack.  A nested ``autotune()`` pushes its overrides; on exit the outer
    context's values are restored.  Sequential contexts do not inherit each
    other's ``tuning_buckets`` or ``round_up``, but they share one cache.
    A cache entry is keyed by the bucket that the runtime size maps to, not
    by the bucket list, so two lists containing the same size (for example
    ``(8, 16)`` and ``(16, 32)``) use the same entry for that size.

    **Using both parameters together** is fully supported:
    ``autotune(tuning_buckets=(100, 300, 600), round_up=True)`` profiles
    at 100, 300, and 600 and, while the context is active, rounds runtime
    sizes *up* to the nearest of those buckets.

    **Bucket scope** -- ``tuning_buckets`` and ``round_up`` apply only
    inside the ``autotune()`` context that sets them.  After it exits, each
    operation maps runtime sizes with its own bucket mapper again.  A tactic
    tuned for a bucket that is not on the operation's own grid (for example
    24 when the operation uses powers of two) is stored under that bucket,
    and outside the context a runtime size maps to a different bucket, so
    that tactic is not found: the lookup uses the entry of the other bucket
    if there is one, otherwise the fallback tactic.  To use such results,
    run inference inside
    ``autotune(False, tuning_buckets=..., round_up=...)`` with the same
    values that were used for tuning.  A cache file does not store these
    settings, and loading it with ``cache=`` does not restore them: pass
    them again together with ``cache=``.

    Examples::

        # Tune and persist results to a cache file
        with autotune(True, cache="my_configs.json"):
            model(inputs)

        # Use custom measurement points
        with autotune(True, tuning_buckets=(64, 128, 256, 512)):
            model(inputs)

        # Round up to next bucket during inference
        with autotune(False, cache="my_configs.json", round_up=True):
            model(inputs)

        # Combine custom buckets with round-up
        with autotune(True, tuning_buckets=(100, 300, 600), round_up=True):
            model(inputs)  # profiles at 100, 300, 600

        # Off-grid buckets: use the same settings at tuning and at inference
        buckets = (8, 16, 24)
        with autotune(True, cache="my_configs.json",
                      tuning_buckets=buckets, round_up=True):
            model(inputs)  # profiles at 8, 16, 24
        with autotune(False, tuning_buckets=buckets, round_up=True):
            model(inputs)  # a batch of 20 uses the tactic tuned for 24
        model(inputs)  # outside: the op's own mapper; 20 may not reach 24

        # Later process: the cache file does not carry the settings,
        # pass them again when loading it
        with autotune(False, cache="my_configs.json",
                      tuning_buckets=buckets, round_up=True):
            model(inputs)

        # Nested contexts: inner overrides, outer restored on exit
        with autotune(True, tuning_buckets=(128, 256)):
            model(inputs)   # uses (128, 256)
            with autotune(True, tuning_buckets=(64, 512)):
                model(inputs)  # uses (64, 512)
            model(inputs)   # back to (128, 256)

        # Skip autotuning for specific ops (use heuristic fallback)
        with autotune(True, skip_ops={"fp4_gemm"}):
            model(inputs)  # mm_fp4 uses heuristic, other ops are autotuned

        # Measure every tactic under sustained CUDA graph execution
        with autotune(True, cuda_graph_profile_replays=20):
            model(inputs)

        # Re-time tactics within 0.5% of the fastest so processes agree more often
        with autotune(True, cache="my_configs.json", tie_tolerance=0.005):
            model(inputs)
    """
    if moe_search_strategy not in (None, "exhaustive", "factorized"):
        raise ValueError(
            "moe_search_strategy must be None, 'exhaustive', or 'factorized'"
        )
    tuner = AutoTuner.get()
    # Resolve before any context state is pushed: an invalid environment value
    # must not leave skip-ops, bucket overrides or the tuning scope installed.
    effective_moe_search_strategy = (
        moe_search_strategy
        if moe_search_strategy is not None
        else tuner._effective_moe_search_strategy
    )

    if tuning_buckets is not None and len(tuning_buckets) == 0:
        raise ValueError(
            "tuning_buckets must contain at least one value when provided; "
            "pass None (or omit) to inherit the current buckets"
        )
    if cuda_graph_profile_replays is not None and cuda_graph_profile_replays < 1:
        raise ValueError("cuda_graph_profile_replays must be at least one")
    if tie_tolerance is not None and not 0 <= tie_tolerance < 1:
        raise ValueError("tie_tolerance must be at least 0 and less than 1")
    if max_candidates is not None and (
        isinstance(max_candidates, bool)
        or not isinstance(max_candidates, int)
        or max_candidates < 0
    ):
        raise ValueError("max_candidates must be a nonnegative integer")
    parsed_tactic_overrides: _TacticOverrideTable | None = None
    if tactic_overrides is not None:
        parsed_tactic_overrides = _parse_tactic_overrides(tactic_overrides)

    # Load configs from cache file on entry (if it exists).  The file's
    # entries are added to any configs loaded earlier in this process (for
    # a key present in several files the file loaded last wins), so a
    # process that keeps one cache file per model, e.g. a serving engine
    # tuning a target model and its speculative draft model, keeps serving
    # every model's configs.  Namespaced product records are single-writer
    # per cache path, so they are reset and then re-read from this file.
    # A file with mismatched metadata is ignored here; whether it may be
    # overwritten on exit is decided by save_configs at save time (it
    # re-reads the file, so a heal or replacement by another process is
    # re-evaluated).
    if cache is not None:
        _warn_v1_cache_file("autotune(cache=...)")
        with tuner._lock:
            tuner._reset_namespaced_records()
            tuner._logged_file_hits.clear()
        if os.path.isfile(cache):
            tuner.load_configs(cache)
        else:
            # Peers with a local file invalidate their hot answers in load_configs.
            with tuner._lock:
                tuner._cache_epoch += 1
            tuner._observe_cache_generation(cache, None)
            if tune_mode:
                _log_cold_cache_hint(os.path.abspath(cache))

    # Push skip_ops onto per-thread stack.  Each entry is the cumulative
    # union so that _effective_skip_ops is an O(1) read from the top.
    skip_ops_stack = tuner._get_skip_ops_stack()
    if skip_ops is not None:
        skip_ops_set = {skip_ops} if isinstance(skip_ops, str) else skip_ops
        current = skip_ops_stack[-1] if skip_ops_stack else frozenset()
        skip_ops_stack.append(current | frozenset(skip_ops_set))

    # Push tuning bucket overrides onto per-thread stack.  Inherits from the
    # current top-of-stack when a parameter is not explicitly supplied.
    override_stack = tuner._get_override_stack()
    current_buckets = override_stack[-1][0] if override_stack else None
    current_round_up = override_stack[-1][1] if override_stack else False
    current_profile_replays = override_stack[-1][2] if override_stack else None
    current_tie_tolerance = override_stack[-1][3] if override_stack else None
    new_buckets = (
        tuple(sorted(set(tuning_buckets)))
        if tuning_buckets is not None
        else current_buckets
    )
    new_round_up = round_up if round_up is not None else current_round_up
    new_profile_replays = (
        cuda_graph_profile_replays
        if cuda_graph_profile_replays is not None
        else current_profile_replays
    )
    new_tie_tolerance = (
        tie_tolerance if tie_tolerance is not None else current_tie_tolerance
    )
    pushed = (
        tuning_buckets is not None
        or round_up is not None
        or cuda_graph_profile_replays is not None
        or tie_tolerance is not None
    )
    if pushed:
        override_stack.append(
            (new_buckets, new_round_up, new_profile_replays, new_tie_tolerance)
        )

    scope_token = _tuning_scope.set(object())

    moe_search_stack = tuner._get_moe_search_stack()
    moe_search_stack.append(effective_moe_search_strategy)

    max_candidates_stack = tuner._get_max_candidates_stack()
    effective_max_candidates = (
        max_candidates
        if max_candidates is not None
        else (max_candidates_stack[-1] if max_candidates_stack else None)
    )
    max_candidates_stack.append(effective_max_candidates)

    tactic_overrides_stack = tuner._get_tactic_overrides_stack()
    previous_override_scope = tuner._override_local.tactic_override_scope
    if tactic_overrides is not None:
        # Even an empty local table must enter the same collective replay scope.
        tuner._override_local.tactic_override_scope = _tuning_scope.get()
    pushed_tactic_overrides = bool(parsed_tactic_overrides)
    if pushed_tactic_overrides:
        assert parsed_tactic_overrides is not None
        tactic_overrides_stack.append(parsed_tactic_overrides)

    # Reference-counted tuning mode: is_tuning_mode stays True as long as
    # at least one autotune(True) context is active, even if an
    # autotune(False) context overlaps on another thread.
    try:
        with tuner._lock:
            if tune_mode:
                tuner._active_tuning_contexts += 1
            old_mode = tuner.is_tuning_mode
            tuner.is_tuning_mode = tuner._active_tuning_contexts > 0
            autotune_enabled = tune_mode and not old_mode
        if autotune_enabled:
            logger.info("[Autotuner]: Autotuning process starts ...")
    except BaseException:
        _tuning_scope.reset(scope_token)
        tuner._override_local.tactic_override_scope = previous_override_scope
        if pushed_tactic_overrides:
            tactic_overrides_stack.pop()
        max_candidates_stack.pop()
        moe_search_stack.pop()
        if pushed:
            override_stack.pop()
        if skip_ops is not None:
            skip_ops_stack.pop()
        raise

    try:
        with tuning_resources_scope() if tune_mode else contextlib.nullcontext():
            yield
    finally:
        _tuning_scope.reset(scope_token)
        with tuner._lock:
            if tune_mode:
                tuner._active_tuning_contexts -= 1
            tuner.is_tuning_mode = tuner._active_tuning_contexts > 0

        # Pop the overrides we pushed (thread-local, no lock needed).
        tuner._override_local.tactic_override_scope = previous_override_scope
        if pushed_tactic_overrides:
            tactic_overrides_stack.pop()
        max_candidates_stack.pop()
        moe_search_stack.pop()
        if pushed:
            override_stack.pop()
        if skip_ops is not None:
            skip_ops_stack.pop()

        if autotune_enabled:
            logger.info("[Autotuner]: Autotuning process ends")

        # A blocklist change can replace this file's saved winner with a
        # different durable alias even when no new profiling made us dirty.
        if (
            cache is not None
            and tune_mode
            and (tuner._dirty or tuner._has_stale_saved_winner(cache))
        ):
            tuner._save_configs(cache)


# Thread-local "currently inside the per-tactic measurement window" flag.
# Set/cleared by ``_profile_measurement_scope`` and queried by
# ``is_in_profile_measurement``.  Distinct from
# ``AutoTuner.is_tuning_mode``, which is True for the entire ``autotune(True)``
# context (cache hits, prep calls, post-``choose_one`` runs, and concurrent
# threads inclusive); ``is_in_profile_measurement`` is True only on the
# specific thread that is actively timing a tactic, and only during the
# warmup + measurement window inside ``_profile_single_kernel``.
_profile_measurement_thread_local = threading.local()


@contextlib.contextmanager
def _profile_measurement_scope():
    """Mark the calling thread as inside the autotuner's per-tactic
    measurement window.  Nested entries are honored via prev/restore so
    correctness doesn't depend on a single entry path.
    """
    prev = getattr(_profile_measurement_thread_local, "active", False)
    _profile_measurement_thread_local.active = True
    try:
        yield
    finally:
        _profile_measurement_thread_local.active = prev


def is_in_profile_measurement() -> bool:
    """Return True iff the calling thread is currently inside the
    autotuner's per-tactic measurement window (warmup + timed run inside
    ``AutoTuner._profile_single_kernel``).

    This is *narrower* than ``AutoTuner.get().is_tuning_mode``:

    - ``is_tuning_mode`` is True for the entire ``autotune(True)`` context,
      including cache lookups, ``do_preparation`` calls, the final invocation
      after ``choose_one`` returns, and any concurrent threads' work.
    - ``is_in_profile_measurement`` is True only on the calling thread, and
      only during the actual measurement window of a single tactic.

    Wrappers that need to bypass per-call optimizations (e.g. CUDA-graph
    preallocated buffers sized for a specific construction-time tile) so
    that the autotuner's tactic comparison is unbiased should consult
    ``is_in_profile_measurement()`` rather than ``is_tuning_mode``.
    """
    return getattr(_profile_measurement_thread_local, "active", False)


_tune_process_group: Optional["torch.distributed.ProcessGroup"] = None


def set_autotune_process_group(
    group: Optional["torch.distributed.ProcessGroup"],
) -> None:
    """All-reduce (mean) per-tactic profile timings across ``group`` so every
    rank's ``argmin`` picks the same tactic.

    Without it, GPU timing noise makes ranks diverge on tactic choice, which
    deadlocks NCCL symmetric-memory allocation (``NCCL_WIN_COLL_SYMMETRIC``).
    Prefer a CPU (``gloo``) subgroup; a NCCL group also works. ``None``
    disables (default); not thread-safe.

    All participants must enable tuning and enter the same operations in order,
    outside CUDA Graph capture. Startup gates check operation/runner order,
    skip decisions, profile count, measurement policy and ordered candidates.
    Rank-local shapes and cache roots may differ. A mismatch raises on every
    participating rank before tactic measurement. Cached selections must agree;
    any miss or disagreement makes every rank re-profile. At the final
    selection in ``choose_one``, the group uses the fallback if ranks disagree.

    Input/candidate/runner preparation OOMs keep coordinated fallback. Other
    caught Python preparation errors raise across the group. Matching nested
    shortlist preparation is supported; mismatched nesting is rejected. These
    checks do not recover missing ranks, failed CUDA contexts or arbitrary
    runner-internal collectives. A rank that never reaches a gate still needs
    the process-group timeout. Delegated protocols own their coordination.
    Serving with tuning disabled performs no collectives. Set the group before
    the first tuning call and clear it after the coordinated warmup.
    CUPTI availability and initialization are checked collectively before
    candidate execution. A tracing failure makes every rank use CUDA events.

    Example::

        set_autotune_process_group(cpu_group)  # gloo subgroup
        try:
            with autotune(True):
                model(inputs)
        finally:
            set_autotune_process_group(None)
    """
    global _tune_process_group
    _tune_process_group = group


def get_autotune_process_group() -> Optional["torch.distributed.ProcessGroup"]:
    """Return the process group previously passed to ``set_autotune_process_group``."""
    return _tune_process_group


def cake_auto_candidate_open(runner_class_name: str) -> bool:
    """Whether ``backend="auto"`` lists the automatic Cake runner of this class now.

    The runner is always the last candidate, so the tuner selects it only
    while tuning or from a cache entry of its class
    (:meth:`AutoTuner.may_select_runner_class`). Otherwise listing it changes
    no selection, so it is left out: the call keeps the runner list and host
    cost of the other backends. ``FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES=1``
    always leaves it out, and so does tuning under an autotune process group
    (:func:`cake_group_tuning`).
    """
    return (
        cake_auto_candidates_enabled()
        and not cake_group_tuning()
        and AutoTuner.get().may_select_runner_class(runner_class_name)
    )


def cake_group_tuning() -> bool:
    """Whether the tuner now tunes under an autotune process group
    (:func:`set_autotune_process_group`).

    Group tuning requires every rank to list the same runners for an op. The
    automatic Cake candidates are offered per operands, per tuning bucket of
    the rank-local batch and per rank-local build outcome, so ranks could
    disagree; they are left out while a group tunes, and every rank lists the
    other backends only. Outside tuning the group checks nothing, and Cake is
    listed as without a group.
    """
    return get_autotune_process_group() is not None and AutoTuner.get().is_tuning_mode


class _TuningGroupError(RuntimeError):
    """A group-wide failure; do not retry it as a rank-local tactic error."""


class _StickyCudaError(RuntimeError):
    """The CUDA context is unusable after a failed tactic; stop tuning."""


def _tactic_identity(
    runner: TunableRunner, inputs, selection: Any, selection_kind
) -> Any:
    """Canonicalize a declared selection shape for group agreement, not execution."""
    return runner.get_tactic_selection_identity(inputs, selection, selection_kind)


def _tuning_group_agreement(
    phase,
    selection,
    status=0,
    error=None,
    identity_runner=None,
    selection_kind=None,
    *,
    signals: list[int] | None = None,
):
    """Exchange a fixed-size phase/selection fingerprint and failure status.

    All startup gates use this envelope so a nested operation meeting its
    parent's preparation gate fails coherently rather than reducing different
    tensor sizes. Rank-local shapes and cache roots are deliberately excluded
    by callers; they need not match in an expert-parallel deployment.
    """
    if torch.cuda.is_current_stream_capturing():
        raise _TuningGroupError(
            "Distributed autotuning cannot synchronize during an active CUDA Graph capture"
        )
    import torch.distributed as dist
    from torch.distributed.distributed_c10d import _get_object_coll_device

    def digest(value):
        encoded = json.dumps(
            _tactic_to_json(value),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        return hashlib.sha256(encoded).digest()

    phase_digest = digest(phase)
    if identity_runner is not None:
        try:
            runner, inputs = identity_runner
            selection = _tactic_identity(runner, inputs, selection, selection_kind)
        except Exception as exc:
            status = 2
            error = f"Cannot identify algorithm for distributed tuning: {exc}"
            selection = None
    try:
        selection_digest = digest(selection)
    except Exception as exc:
        selection_digest = bytes(32)
        status = 2
        error = f"unrepresentable selection: {exc}"
    device = _get_object_coll_device(_tune_process_group)
    agreement = torch.tensor(
        [
            status,
            *phase_digest,
            *(-v for v in phase_digest),
            *selection_digest,
            *(-v for v in selection_digest),
            # MAX also agrees on whether any rank would discard unscoped
            # or group-scoped state. Reserve both slots at every phase.
            int(bool(signals[0])) if signals is not None else 0,
            int(bool(signals[1])) if signals is not None else 0,
        ],
        dtype=torch.int32,
        device=device,
    )
    dist.all_reduce(agreement, op=dist.ReduceOp.MAX, group=_tune_process_group)
    if not torch.equal(agreement[1:33], -agreement[33:65]):
        raise _TuningGroupError(f"Autotune group phase mismatch at {phase!r}")
    if signals is not None:
        signals[0] = int(agreement[129].item())
        signals[1] = int(agreement[130].item())
    group_status = int(agreement[0].item())
    if group_status >= 2:
        detail = error or "another rank failed preparation"
        raise _TuningGroupError(f"Autotune group failure at {phase!r}: {detail}")
    return group_status, torch.equal(agreement[65:97], -agreement[97:129])


def _check_tuning_group_phase(
    phase,
    selection=(),
    error=None,
    identity_runner=None,
    selection_kind=None,
    *,
    batch_ready=False,
) -> bool:
    """Check the plan even when a rank opts out of an optional next step."""
    if _tune_process_group is None:
        return False
    # MAX yields -1 only if every rank explicitly opts in. Older ranks
    # send 0 for success and continue with per-profile cache agreement.
    status, agreed = _tuning_group_agreement(
        phase,
        selection,
        2 if error else -int(batch_ready),
        error,
        identity_runner,
        selection_kind,
    )
    if not agreed:
        raise _TuningGroupError(
            f"Autotune group plan mismatch at {phase!r}: local selection={repr(selection)[:512]}"
        )
    return status == -1


def _sync_oom_across_tune_group(
    local_oom: bool,
    *,
    phase="preparation",
    selection=(),
    error=None,
    identity_runner=None,
    selection_kind=None,
    signals: list[int] | None = None,
) -> bool:
    """Coordinate preparation errors and its plan before profiling starts."""
    if _tune_process_group is None:
        return local_oom
    status, agreed = _tuning_group_agreement(
        phase,
        selection,
        2 if error else int(local_oom),
        error,
        identity_runner,
        selection_kind,
        signals=signals,
    )
    if status:
        return True
    if not agreed:
        raise _TuningGroupError(
            f"Autotune group plan mismatch at {phase!r}: local selection={repr(selection)[:512]}"
        )
    return False


def _cache_hit_identity(selection, identity_runner, selection_kind):
    # Check the persisted form even if the identity hook would mask it.
    json.dumps(_tactic_to_json(selection), allow_nan=False)
    if identity_runner is None:
        return selection
    runner, inputs = identity_runner
    return _tactic_identity(runner, inputs, selection, selection_kind)


def _all_ranks_hit_cache(
    local_hit: bool,
    selection: Any = None,
    *,
    phase="cache",
    identity_runner=None,
    selection_kind=None,
    signals: list[int] | None = None,
) -> bool:
    """Require the same usable selection on every rank."""
    if _tune_process_group is None:
        return local_hit
    if local_hit:
        try:
            # Invalid persisted selections remain cache misses, not fatal plans.
            selection = _cache_hit_identity(selection, identity_runner, selection_kind)
        except Exception:
            local_hit = False
    status, agreed = _tuning_group_agreement(
        phase, selection if local_hit else None, int(not local_hit), signals=signals
    )
    return not status and agreed


def _sticky_cuda_error() -> Exception | None:
    """Return the error that left the CUDA context unusable, if any.

    The first synchronize may fail just to report the failed tactic itself. A
    sticky error (an illegal memory access, a device-side assert, ...) cannot
    be cleared and fails every later CUDA call, so it fails the second too.

    The capture check comes before both: a device synchronize during capture
    does not merely fail, it invalidates the capture, and suppressing its
    exception would hide that. ``choose_one`` and ``rank_tactics`` refuse to
    start profiling during capture; this check remains as a backstop.
    """
    if not torch.cuda.is_initialized():
        return None
    try:
        if torch.cuda.is_current_stream_capturing():
            return None
        with contextlib.suppress(Exception):
            torch.cuda.synchronize()
        torch.cuda.synchronize()
    except Exception as error:
        return error
    return None


def _collective_ranks(group) -> tuple[int, ...] | None:
    """Identify equivalent process groups without retaining their resources."""
    if isinstance(group, tuple):
        return group
    if (
        isinstance(group, torch.distributed.ProcessGroup)
        and torch.distributed.is_initialized()
    ):
        return tuple(torch.distributed.get_process_group_ranks(group))
    return None


@dataclass(frozen=True, slots=True)
class ProfilingCacheKey:
    """Immutable key identifying a profiled (op, runner, shape) combination.

    ``runner_hash`` is excluded from the file key because it captures runtime
    identity (address / id) and would differ across processes for the same
    runner class.  ``nearest_profile`` replaces raw input shapes so that
    shapes that fall in the same tuning bucket share a single cache entry.
    """

    custom_op: str
    runner_class_name: str
    runner_hash: int
    nearest_profile: tuple[tuple[int, ...], ...]
    extras: tuple[Any, ...]
    # A local winner is agreed only by these ranks. Like runner_hash this is
    # deliberately absent from key_fields and the on-disk format.
    collective_ranks: tuple[int, ...] | None = None

    @property
    def key_fields(
        self,
    ) -> tuple[str, str, tuple[tuple[int, ...], ...], tuple[Any, ...]]:
        """The runner-identity-free fields that define this entry.

        Excludes ``runner_hash`` (runtime id) exactly like ``file_key``, and
        is a cheap hashable tuple.  The warm serving path memoises on this
        instead of ``file_key`` so steady-state lookups never build the
        ``str()`` key -- that string is only needed to address an on-disk
        entry, i.e. on a cold store read.
        """
        return (
            self.custom_op,
            self.runner_class_name,
            self.nearest_profile,
            self.extras,
        )

    @property
    def file_key(self) -> str:
        """Stable string key suitable for on-disk serialisation."""
        return str(self.key_fields)


_RunnerAliasKeys: TypeAlias = dict[
    tuple[tuple | None, tuple[int, ...] | None, tuple], tuple[ProfilingCacheKey, tuple]
]
_RunnerAliasEntry: TypeAlias = tuple[weakref.ref, _RunnerAliasKeys, _RunnerAliasKeys]
_MemoryHit: TypeAlias = tuple[tuple | None, ProfilingCacheKey, tuple, TunableRunner]


class _SortedFrozensetText(tuple):
    """A frozenset's items in sorted order that still prints as a frozenset."""

    def __repr__(self) -> str:
        return f"frozenset({{{', '.join(map(repr, self))}}})" if self else "frozenset()"


def _canonical_signature(value: Any) -> Any:
    """Order frozensets so a signature's persisted text is process-stable.

    ``str()`` of a frozenset of strings depends on the per-process hash seed,
    so equal signatures could otherwise be written differently. Frozensets
    keep their ``frozenset(...)`` text so they never match an equal tuple.
    """
    if isinstance(value, frozenset):
        return _SortedFrozensetText(
            sorted((_canonical_signature(v) for v in value), key=repr)
        )
    if isinstance(value, tuple):
        items = tuple(_canonical_signature(v) for v in value)
        return (
            value if all(a is b for a, b in zip(items, value, strict=True)) else items
        )
    return value


@dataclass(frozen=True)
class _ProfilingCandidates:
    runtime_keys: (
        frozenset[tuple[str, int, tuple[Any, ...], tuple[Any, ...] | None, bool]] | None
    )
    file_keys: tuple[str, ...] | None

    @staticmethod
    def tactic_keys(
        runners: list[TunableRunner], inputs: list[torch.Tensor]
    ) -> list[tuple[Any, ...] | None]:
        return [r.get_tactic_cache_key(inputs) for r in runners]

    @classmethod
    def from_runners(
        cls,
        runners: list[TunableRunner],
        inputs: list[torch.Tensor],
        tactic_keys: list[tuple[Any, ...] | None] | None = None,
        *,
        race_default: bool = False,
    ) -> "_ProfilingCandidates | None":
        """Build coverage keys; ``tactic_keys`` reuses signatures read earlier."""
        if tactic_keys is None:
            tactic_keys = cls.tactic_keys(runners, inputs)
        if len(runners) == 1 and tactic_keys[0] is None:
            return None
        runner_keys = [
            (type(r).__name__, hash(r), r.get_cache_key_extras(inputs), tactic_key)
            for r, tactic_key in zip(runners, tactic_keys, strict=True)
        ]
        runtime_keys = {(*key, False) for key in runner_keys}
        if race_default:
            # Only the first runner's fallback races in a v2 comparison, so
            # callers sharing a cache key must keep runner order stable.
            runtime_keys.add((*runner_keys[0], True))
        file_keys = {
            str(
                (name, extras)
                if tactic_key is None and not is_default
                else (
                    name,
                    extras,
                    None if tactic_key is None else _canonical_signature(tactic_key),
                    is_default,
                )
            )
            for name, _, extras, tactic_key, is_default in runtime_keys
        }
        # Persisted keys omit runtime hashes, so collisions make coverage ambiguous.
        return cls(
            frozenset(runtime_keys),
            tuple(sorted(file_keys)) if len(file_keys) == len(runtime_keys) else None,
        )

    def covered_by_file(self, saved_keys: Any) -> bool:
        return (
            self.file_keys is not None
            and isinstance(saved_keys, (tuple, list))
            and all(key in saved_keys for key in self.file_keys)
        )

    def covers(self, requested: "_ProfilingCandidates") -> bool:
        if self.runtime_keys is None:
            return requested.covered_by_file(self.file_keys)
        assert requested.runtime_keys is not None
        return requested.runtime_keys.issubset(self.runtime_keys)


@dataclass
class AutoTunerStatistics:
    """Statistics collected by the AutoTuner.

    Attributes:
        cache_misses (int): Number of cache misses requiring fallback
        cache_miss_config_collection (Dict[str, Set[OptimizationProfile]]): Collection of configs that caused cache misses
        failed_profiling_count (Dict[str, int]): Number of failed profiling attempts per operation
        tuned_op_total_configs (Dict[str, int]): Total configurations tried per operation
        tuned_op_successful_configs (Dict[str, int]): Successful configurations per operation
    """

    cache_misses: int = 0
    cache_miss_config_collection: dict[str, set[OptimizationProfile]] = field(
        default_factory=dict[str, set[OptimizationProfile]]
    )
    failed_profiling_count: dict[str, set[ProfilingCacheKey]] = field(
        default_factory=dict[str, set[ProfilingCacheKey]]
    )
    tuned_op_total_configs: dict[str, int] = field(default_factory=dict[str, int])
    tuned_op_successful_configs: dict[str, int] = field(default_factory=dict[str, int])
    # Maps "custom_op::RunnerClass" to sets of tactic values that failed.
    # Used by the offline blocklist generator to extract per-tactic pass/fail.
    failed_tactics: dict[str, set[Any]] = field(default_factory=dict[str, set[Any]])

    def __str__(self) -> str:
        """Return a string representation of collected statistics."""
        stats_str = ""
        stats_str += f"Cache misses: {self.cache_misses}\n"
        if self.cache_miss_config_collection:
            stats_str += "Cache miss config collection:\n"
            for op, profiles in sorted(self.cache_miss_config_collection.items()):
                stats_str += f"  {op}:\n"
                for profile in sorted(profiles, key=str):
                    stats_str += f"    - Config: {profile}\n"

        if self.tuned_op_total_configs:
            stats_str += "Tuned operations:\n"
            for op in sorted(self.tuned_op_total_configs.keys()):
                total = self.tuned_op_total_configs[op]
                successful = self.tuned_op_successful_configs.get(op, 0)
                failed = len(self.failed_profiling_count.get(op, set()))
                success_rate = (successful / total * 100) if total > 0 else 0
                stats_str += f"  {op}:\n"
                stats_str += f"    - Total configs tried: {total}\n"
                stats_str += f"    - Successful configs: {successful}\n"
                stats_str += f"    - Failed profiling count: {failed}\n"
                if failed > 0:
                    stats_str += "    - Failed profiling combinations:\n"
                    for failed_key in self.failed_profiling_count[op]:
                        stats_str += f"      - {failed_key}\n"
                stats_str += f"    - Success rate: {success_rate:.1f}%\n"

        return stats_str


class _CuptiInfraError(RuntimeError):
    """CUPTI infrastructure (enable/register/attribution) failed — typically
    another profiler holding the legacy single-subscriber slot.  Distinct
    from kernel failures so the caller can fall back to CUDA events for the
    process instead of marking every tactic as failed."""


def _sync_cupti_status(status: int) -> int:
    """Agree on success (0), tracing failure (1), or candidate failure (2)."""
    if _tune_process_group is None:
        return status

    import torch.distributed as dist
    from torch.distributed.distributed_c10d import _get_object_coll_device

    device = _get_object_coll_device(_tune_process_group)
    result = torch.tensor([status], dtype=torch.int32, device=device)
    dist.all_reduce(result, op=dist.ReduceOp.MAX, group=_tune_process_group)
    return int(result.item())


@functools.cache
def _load_cupti():
    """Return the ``cupti`` module if cupti-python >= 13 is usable, else None.

    Cached so the availability check (and its warning) happens once per
    process.
    """
    try:
        import importlib.metadata

        from cupti import cupti as cupti_module

        version = importlib.metadata.version("cupti-python")
        if int(version.split(".")[0]) < 13:
            logger.warning(
                f"[Autotuner]: the cupti timer requires cupti-python >= 13, "
                f"found {version}; falling back to CUDA events."
            )
            return None
        # Pre-check recommended by the CUPTI docs: if another tracing
        # session is already running in this process (Nsight Systems,
        # torch.profiler/Kineto), the legacy single-subscriber activity
        # API would conflict -- degrade to CUDA events up front instead
        # of erroring inside the measurement loop.
        try:
            if cupti_module.is_tracing_session_running():
                logger.warning(
                    "[Autotuner]: a CUPTI tracing session is already running "
                    "in this process (e.g. Nsight Systems or torch.profiler); "
                    "the legacy activity API is single-subscriber, so the "
                    "cupti timer falls back to CUDA events."
                )
                return None
        except Exception:
            pass  # probe unsupported -- rely on the _CuptiInfraError fallback
        return cupti_module
    except Exception as e:
        logger.warning(
            f"[Autotuner]: cupti timer requested but cupti-python is "
            f"unavailable ({e}); falling back to CUDA events."
        )
        return None


def _cupti_measure_spans(
    run_iteration: Callable[[], None],
    repeat: int,
    prologue: Optional[Callable[[], None]] = None,
    check_ready: Optional[Callable[[str | None], None]] = None,
    *,
    prepare: Optional[Callable[[], None]] = None,
) -> list[float]:
    """Time *run_iteration* ``repeat`` times, returning per-iteration GPU
    kernel spans in milliseconds (first kernel start to last kernel end,
    from CUPTI activity records).

    *prologue* (e.g. a cold-L2 flush), if given, runs once per iteration
    BEFORE the correlation bracket opens and is drained by the same
    synchronize, so its kernels are structurally excluded from the span.

    Each iteration is bracketed by a device synchronize and CPU timestamps;
    launch-API records inside the bracket give the correlation ids whose
    kernel records form the iteration (mirrors
    ``flashinfer.testing.bench_gpu_time_with_cupti``).  Span endpoints are
    GPU-side timestamps, so host launch latency is structurally excluded —
    no delay kernel needed.  Deliberately no ``cupti.finalize()`` (this runs
    once per tactic; flush + disable suffices) and deliberately
    per-measurement enable/disable so tracing does not stay active between
    candidates.

    Collective callers can supply ``check_ready`` to agree on initialization
    before launching any kernels. It receives the local error or None and must
    raise on every rank if any rank failed initialization. ``prepare`` runs once
    after that check, outside the measured windows, for warmup and graph capture.

    Raises:
        _CuptiInfraError: CUPTI activity tracing could not be initialised
            (e.g. another subscriber holds the single-subscriber activity
            API).  Callers timing tactics must catch it and fall back to
            CUDA-event timing, as ``_profile_single_kernel`` does.
    """
    cupti = _load_cupti()
    assert cupti is not None

    launches: list[tuple[int, int]] = []  # (start_ts, correlation_id)
    kernels: list[tuple[int, int, int]] = []  # (start_ts, end_ts, correlation_id)

    def buffer_requested():
        return 8 * 1024 * 1024, 0

    def buffer_completed(activities):
        for a in activities:
            if a.kind == cupti.ActivityKind.CONCURRENT_KERNEL:
                kernels.append((a.start, a.end, a.correlation_id))
            elif a.kind in (
                cupti.ActivityKind.RUNTIME,
                cupti.ActivityKind.DRIVER,
            ):
                launches.append((a.start, a.correlation_id))

    kinds = (
        cupti.ActivityKind.RUNTIME,
        cupti.ActivityKind.DRIVER,
        cupti.ActivityKind.CONCURRENT_KERNEL,
    )
    iter_windows: list[tuple[int, int]] = []
    enabled: list[Any] = []
    try:
        for kind in kinds:
            cupti.activity_enable(kind)
            enabled.append(kind)
        cupti.activity_register_callbacks(buffer_requested, buffer_completed)
    except Exception as e:
        # Partial-init failure: disable whatever was enabled so no tracing
        # overhead leaks into the rest of the process.
        for kind in enabled:
            with contextlib.suppress(Exception):
                cupti.activity_disable(kind)
        if check_ready is not None:
            check_ready(str(e))
        raise _CuptiInfraError(str(e)) from e
    try:
        if check_ready is not None:
            check_ready(None)
        if prepare is not None:
            prepare()
        for _ in range(repeat):
            if prologue is not None:
                prologue()
            # Drains both the prologue (e.g. flush) and any prior work, so t0
            # is taken after the prologue's kernels complete -> their launch
            # records precede the [t0, t1] window and are excluded from the span.
            torch.cuda.synchronize()
            t0 = cupti.get_timestamp()
            run_iteration()
            t1 = cupti.get_timestamp()
            torch.cuda.synchronize()
            iter_windows.append((t0, t1))
    finally:
        # Disable must run even if flush raises (and vice versa must not
        # mask the original measurement exception).
        try:
            cupti.activity_flush_all(0)
        finally:
            for kind in enabled:
                with contextlib.suppress(Exception):
                    cupti.activity_disable(kind)

    launches.sort()
    launch_starts = [entry[0] for entry in launches]
    kernels_by_corr: dict[int, list[tuple[int, int]]] = {}
    for k_start, k_end, corr_id in kernels:
        kernels_by_corr.setdefault(corr_id, []).append((k_start, k_end))

    spans_ms: list[float] = []
    for idx, (t0, t1) in enumerate(iter_windows):
        lo = bisect.bisect_left(launch_starts, t0)
        hi = bisect.bisect_right(launch_starts, t1)
        corr_ids = set(launches[i][1] for i in range(lo, hi))
        iter_kernels = [
            span for corr_id in corr_ids for span in kernels_by_corr.get(corr_id, ())
        ]
        if not iter_kernels:
            # Kernels ran (the iteration completed) but no records arrived:
            # the classic symptom of another subscriber consuming them.
            raise _CuptiInfraError(
                f"CUPTI recorded no kernel activity for profiling iteration {idx}"
            )
        span_ns = max(end for _, end in iter_kernels) - min(
            start for start, _ in iter_kernels
        )
        spans_ms.append(span_ns / 1e6)
    # The registered callback closure outlives this call; drop its payload.
    launches.clear()
    kernels.clear()
    return spans_ms


@functools.lru_cache(maxsize=16384)
def load_from_file(file_key: str) -> tuple[bool, int, Any, None]:
    # Returns (is_cache_hit, runner_id, tactic, profile). The runner_id slot
    # is a legacy placeholder from the on-disk format; the caller resolves
    # the runner from the file_key and ignores this slot.
    module_name = get_config_path(is_module=True)
    try:
        module = importlib.import_module(module_name)
        best_configs = module.best_configs
    except (ImportError, AttributeError):
        best_configs = None
    if best_configs is not None:
        if file_key in best_configs:
            logger.info(f"[Autotuner]: Loading configs for {file_key} from file.")
            return True, best_configs[file_key][0], best_configs[file_key][1], None
    logger.info(
        f"[Autotuner]: Loading configs for {file_key} from file failed; Using default configs instead."
    )
    return False, 0, -1, None


@functools.cache
def _bundled_configs_hold_runner_class(runner_class_name: str) -> bool:
    """Whether a bundled config module that :func:`load_from_file` may read
    holds an entry of the runner class (a file key whose runner field is its
    name). Every module of the package is checked, so no device is queried."""
    try:
        package = importlib.import_module("flashinfer.tuning_configs")
        names = [info.name for info in pkgutil.iter_modules(package.__path__)]
    except Exception:
        return False
    # File keys are str((custom_op, runner_class_name, profile, extras)).
    field = f", {runner_class_name!r}, "
    for name in names:
        try:
            best_configs = importlib.import_module(
                f"flashinfer.tuning_configs.{name}"
            ).best_configs
        except Exception:
            continue
        if any(isinstance(key, str) and field in key for key in best_configs):
            return True
    return False


# A single entry pushed by the autotune() context manager onto the per-thread
# override stack.  First element is the sorted tuple of tuning bucket values
# (None means "inherit from enclosing context / use default"), second element
# is the round_up flag that controls whether runtime shapes are rounded up to
# the nearest bucket, the third is the optional CUDA graph replay count, and
# the fourth the optional near-tie tolerance, which leaves TuningConfig alone.
Override: TypeAlias = tuple[tuple[int, ...] | None, bool, int | None, float | None]

# Per-thread stack of Override entries.  The top of the stack (index -1) is
# the currently active override; inner autotune() contexts push, outer ones pop.
OverrideStack: TypeAlias = list[Override]

_NO_SKIP_OPS: frozenset[str] = frozenset()


class _OverrideLocal(threading.local):
    stack: OverrideStack
    moe_search_stack: list[str]
    max_candidates_stack: list[int | None]
    tactic_overrides_stack: list[_TacticOverrideTable]
    tactic_override_scope: object | None = None
    active_tuning_op_stack: list[str]


class _SkipOpsLocal(threading.local):
    stack: list[frozenset[str]]


class _SaveLocal(threading.local):
    refusal: str | None = None


class _V2Local(threading.local):
    """Per-thread record of the (single, non-nestable) active autotune_v2
    context.

    Design doc: ``docs/design_docs/autotuner_v2.md`` §2.1 (attach semantics,
    why v2 does not nest).  It governs the ``autotune_v2`` state and hook
    sites in this file only — the v1 ``autotune()`` / ``save_configs`` /
    ``load_configs`` path predates it and is not covered.

    ``active`` — a v2 context is open on this thread.
    ``store``  — its managed store (``None`` = disk forbidden this context).
    ``measure``— its MeasurementPolicy (or ``None``).
    """

    active: bool = False
    store: Any = None
    measure: Any = None
    cache_scope: str = "process"
    # Each diagnostic frame must observe its own first lookup.
    replay_frame_ids = itertools.count(1)
    replay_frame_id: int = 0
    managed_only: bool = False
    replay_report: Any = None
    strict_replay: bool = False
    provisional: dict[tuple, tuple] | None = None


class AutoTuner:
    """AutoTuner for optimizing TensorRT-LLM operations.

    This class handles automatic performance tuning of tensor operations by profiling
    different implementations and caching the best performing configurations.

    Args:
        warmup (int): Number of warmup iterations before profiling (default: 3)
        repeat (int): Number of profiling iterations for averaging (default: 10)
        stream_delay_micro_secs (int): Delay on CUDA stream before the profiled kernel runs in microseconds (default: 5000)
    """

    _CUDA_GRAPH_DELAY_MICRO_SECS = 100
    _COLD_CHAIN_SAMPLE_BUDGET_MS = 10.0
    # Near-tie settling (autotune(tie_tolerance=...)); see _settle_near_ties.
    _TIE_MAX_CONTENDERS = 4
    _TIE_CONFIRM_ROUNDS = 2
    _instance = None
    _class_lock = threading.Lock()

    def __init__(
        self, warmup: int = 3, repeat: int = 10, stream_delay_micro_secs: int = 5000
    ):
        self.repeat = repeat
        self.warmup = warmup
        self.stream_delay_micro_secs = stream_delay_micro_secs
        # Saving one group's winner must not mark another's as saved, even
        # when their portable file keys and destination paths coincide.
        self._tuned_file_key_generations: dict[tuple, int] = {}
        self._saved_tuned_generations: dict[str, dict[tuple, int]] = {}
        self.profiling_cache = _WinnerSourceDict(
            self._tuned_file_key_generations, track_aliases=True
        )
        self._provisional_winners: dict[ProfilingCacheKey, tuple] = {}
        self._partition_provisional_winners: dict[
            tuple[tuple, ProfilingCacheKey], tuple
        ] = {}
        # A runner's hash can change in place. Track its durable and provisional
        # aliases by instance id, with a weak reference to detect id reuse.
        self._runner_alias_keys: dict[int, _RunnerAliasEntry] = {}
        # Equal-hash instances can independently keep the same winner alive.
        self._alias_key_consumers: dict[
            tuple[tuple | None, ProfilingCacheKey], set[int]
        ] = {}
        self._stale_runner_alias_refs: list[tuple[int, weakref.ref]] = []
        self._draining_stale_runner_alias_refs: bool = False
        # Ranked shortlists are process-local. Persisted configs retain the
        # selected winner; a later tuning session rebuilds the shortlist when
        # compound refinement needs more than one candidate. Each shortlist is
        # stored with the replay/L2 policy it was measured under and the
        # runner's tactic-pool signature, because the cache key includes
        # neither.
        self._ranked_tactics_cache: dict[
            ProfilingCacheKey, tuple[tuple[Any, ...], tuple[Any, ...]]
        ] = {}
        self._ranked_tactics_partitions: dict[tuple, dict] = {}
        # Keep measurement provenance separate from the runtime cache key.
        # This lets a different profiling policy retune the same workload while
        # keeping the selected tactic reachable after autotune() exits.
        self._profiling_cache_policies: dict[tuple, tuple | None] = {}
        # How each profiled winner was chosen, keyed and saved like its policy.
        self._profiling_cache_selections: dict[tuple, dict[str, Any]] = {}
        self._profiling_cache_candidates: dict[tuple, _ProfilingCandidates] = {}
        self.is_tuning_mode = False
        self._active_tuning_contexts = 0
        # Set after a CUPTI infrastructure failure (e.g. another profiler
        # holds the single-subscriber slot): timer="cupti" then falls back
        # to CUDA events for the rest of the process.
        self._cupti_disabled = False

        # Reentrant lock protecting all mutable state on this instance.
        # RLock is used because choose_one() calls search_cache() internally.
        self._lock = threading.RLock()

        # Add statistics tracking
        self.stats = AutoTunerStatistics()

        self.profiling_debug = True

        # Offline tactics blocklist (loaded via env var or explicit call).
        # Lazy import to avoid circular dependency (tactics_blocklist
        # imports _METADATA_KEY / _collect_metadata from this module).
        from flashinfer.tactics_blocklist import TacticsBlocklist

        self._blocklist = TacticsBlocklist()
        _bl_path = os.environ.get("FLASHINFER_TACTICS_BLOCKLIST")
        if _bl_path:
            if os.path.isfile(_bl_path):
                self._blocklist.load(_bl_path)
            else:
                logger.warning(
                    f"[Autotuner]: Tactics blocklist file not found at {_bl_path}"
                )

        # Declarative tactic overrides loaded once from FLASHINFER_TACTIC_OVERRIDES
        # (context-scoped overrides are pushed via autotune(tactic_overrides=...)).
        self._env_tactic_overrides: _TacticOverrideTable | None = None
        self._logged_override_hits: set[tuple[str, str, str]] = set()
        self._warned_nested_stage_overrides: set[tuple[str, str]] = set()
        _override_path = os.environ.get("FLASHINFER_TACTIC_OVERRIDES")
        if _override_path:
            if os.path.isfile(_override_path):
                try:
                    table = _parse_tactic_overrides(_override_path)
                    if table:
                        self._env_tactic_overrides = table
                        _advance_winner_sources_generation()
                        logger.info(
                            f"[Autotuner]: Loaded {len(table)} tactic override(s) "
                            f"from {table.source}"
                        )
                except Exception as exc:
                    logger.warning(
                        f"[Autotuner]: Failed to load tactic overrides from "
                        f"{_override_path}: {exc}"
                    )
            else:
                logger.warning(
                    f"[Autotuner]: Tactic overrides file not found at {_override_path}"
                )

        # User-loaded configs from JSON files (populated by load_configs or autotune(cache=))
        self._file_configs: dict[str, tuple[str, Any]] = _WinnerSourceDict()
        # Workspace loads are visible only to participants. An overlapping
        # group can construct a workspace with the exact same file keys.
        self._group_file_configs: dict[tuple, dict[str, tuple]] = {}
        self._file_config_policies: dict[str, tuple[Any, ...]] = {}
        self._file_config_selections: dict[str, dict[str, Any]] = {}
        # Keep disk merges from reviving superseded runners, including when
        # exporting the same cache to more than one path. Reset by clear_cache.
        self._invalidated_file_keys: set[str] = set()
        # Compare each source with what it last loaded or wrote at this path.
        # A sibling group may have observed a newer version of the same key.
        self._loaded_file_entries: dict[str, dict[str, Any]] = {}
        self._group_loaded_file_entries: dict[
            tuple[str, tuple[int, ...]], dict[str, Any]
        ] = {}
        # Cache-file keys dropped because their tactic is blocklisted, so a
        # lookup for one reports "blocklisted_tactic" rather than "not_found"
        # whichever of the blocklist and the cache file was loaded first.
        # Kept across autotune(cache=...) entries: save_configs re-reads the
        # target file and needs these keys to drop a still-blocked on-disk
        # entry it merges; only clear_cache() resets the set.
        self._blocklisted_file_keys: set[str] = set()
        # Reject legacy entries within one managed/policy identity without
        # deleting the user's global v1 configs. Keep these across v2 reload.
        self._excluded_file_keys: dict[tuple | None, set[str]] = {}
        self._group_excluded_file_keys: dict[
            tuple[tuple | None, tuple[int, ...]], set[str]
        ] = {}
        # Group-rejected entries stay skipped across managed-cache reloads while
        # serving, until a later tune publishes or agrees on that bucket.
        self._rejected_file_keys: dict[tuple | None, set[str]] = {}
        self._group_rejected_file_keys: dict[
            tuple[tuple | None, tuple[int, ...]], set[str]
        ] = {}
        # AMBIENT managed store attached by autotune_v2 (ManagedAutotuneCache).
        # Design doc: docs/design_docs/autotuner_v2.md §2.1 -- process-lifetime
        # attach is forced by both consumers serving OUTSIDE any context; a
        # context-scoped store would silently regress serving to heuristics.
        # Serves context-free lookups for the remainder of the process, like
        # load_configs.  Disjoint from _file_configs by design: v1
        # save_configs must never observe v2 entries.  Protected by _lock.
        # A persistent autotune_v2 context sets this last-wins so bare,
        # context-free serving keeps resolving to it; inside a context the
        # per-thread _v2_local record overrides it (see _active_managed_store).
        self._managed_cache: Any | None = None
        self._cache_epoch = 0
        self._served_epochs: dict[tuple, int] = {}
        # Process-wide registry of managed store objects keyed by identity
        # (root, canonical-manifest): switching between identities reuses the
        # same store object (and its hit/miss memos) instead of rebuilding +
        # re-reading disk.  Explicit invalidation is autotune_v2_reload() /
        # clear_cache(), never an implicit switch.
        self._managed_stores: dict[tuple[str, str], Any] = {}
        # Per-thread record of the single active autotune_v2 context (no
        # stack: v2 does not nest).  Keeps concurrent threads isolated.
        self._v2_local: _V2Local = _V2Local()
        self._save_local: _SaveLocal = _SaveLocal()
        # Managed hits decoded from JSON once, then served from memory.
        # Keyed by (root, env_hash, key_fields): the cheap runner-identity-
        # free ProfilingCacheKey tuple (not the str() file_key), so the warm
        # path builds no string.  Entries decoded from one store identity are
        # never served under another's.
        self._managed_decoded: dict[tuple[str, str, tuple], _ManagedCacheRecord] = {}
        # Store identities already bulk-read into _managed_decoded, so a
        # re-attach of the same store does not re-scan the entries directory.
        self._preloaded_stores: set[tuple[str, str]] = set()
        # In-memory winner-cache partitions keyed by store/policy identity;
        # the default (v1) partition is `profiling_cache` itself.  Winners
        # tuned under one measurement identity must not short-circuit
        # tuning under another (they may legitimately differ).
        self._winner_partitions: dict[tuple, _WinnerSourceDict] = _WinnerSourceDict()
        # (winner-source generation, runner class names of every entry in
        # profiling_cache, _winner_partitions and _file_configs); see
        # may_select_runner_class.
        self._runner_class_names_memo: tuple[int, frozenset[str]] = (
            -1,
            frozenset(),
        )
        # Track which file config keys have been logged (to avoid per-call spam)
        self._logged_file_hits: set[tuple[str, str]] = set()
        # (op, runner, source) triples whose cached tactic failed
        # revalidation, so the warning fires once, not per call.
        self._logged_invalid_tactic: set[tuple[str, str, str]] = set()
        # Cache-metadata mismatch severities ("hard"/"soft") already logged at
        # WARNING; repeats for further cache files are logged at DEBUG (a
        # deployment can touch dozens of cache files per process).
        self._warned_cache_mismatch: set[str] = set()
        # Track which (custom_op, profile-shape signature) pairs have already
        # produced an out-of-range cache-miss warning, so we warn at most
        # once per unique missing shape.
        self._logged_cache_miss_oor: set[tuple[str, tuple[tuple[int, ...], ...]]] = (
            set()
        )
        # Per-op memo of _has_tune_data's in-memory scan, valid for one value of
        # _dirty_seq (every winner publication bumps it; clear_cache resets it
        # and empties this memo).
        self._tune_data_memo: dict[str, tuple[int, bool]] = {}
        # Set when new profiling results are added; cleared on save.
        self._dirty = False
        self._dirty_seq = 0
        # Product-owned current-schema records persisted beside tactic records.
        self._namespaced_records: dict[str, dict[str, Any]] = {}
        # Namespace index of JSON results, partitioned like managed winners.
        self._protocol_record_partitions: dict[tuple, dict[str, dict[str, Any]]] = {}
        self._protocol_cache_generation = 0
        # Namespaces changed in this process and requiring single-writer checks.
        self._dirty_namespaces: set[str] = set()
        # A tactic export can advance the generation without importing records.
        self._observed_cache_generations: dict[str, str | None] = {}
        # Disk namespaces still unverified at that generation. None blocks all.
        self._unobserved_cache_namespaces: dict[str, set[str] | None] = {}
        self._namespaced_records_epoch = 0

        # Per-thread stack of (tuning_buckets, round_up,
        # cuda_graph_profile_replays) overrides set by
        # autotune() context manager.  Using threading.local ensures concurrent
        # autotune() contexts on different threads don't clobber each other.
        self._override_local: _OverrideLocal = _OverrideLocal()
        # Per-thread stack of frozenset[str] for skip_ops overrides.
        self._skip_ops_local: _SkipOpsLocal = _SkipOpsLocal()
        # Measure-derived TuningConfig variants, keyed by original config
        # identity (same rationale as _override_config_cache below).
        self._measure_config_cache: weakref.WeakKeyDictionary[
            TuningConfig, dict[tuple[bool, bool, bool], TuningConfig]
        ] = weakref.WeakKeyDictionary()
        # Cache overridden TuningConfig objects to keep stable object identity
        # for the nearest-profile LRU cache.
        # Two-level: WeakKeyDictionary[TuningConfig,
        # Dict[(buckets, round_up, profile_replays), TuningConfig]]
        # keyed by identity so configs that share a hash but carry distinct
        # closures (e.g. gen/map buckets, tensor_initializers) don't collide.
        self._override_config_cache: weakref.WeakKeyDictionary[
            TuningConfig,
            dict[tuple[tuple[int, ...] | None, bool, int | None], TuningConfig],
        ] = weakref.WeakKeyDictionary()

        # Timing backend: globaltimer kernel vs cuda events.
        # FLASHINFER_AUTOTUNE_TIMER env var overrides auto-detection:
        #   "globaltimer" -> force globaltimer
        #   "cuda_event"  -> force cuda events
        #   unset/default -> auto-detect via is_confidential_compute()
        timer_env = os.getenv("FLASHINFER_AUTOTUNE_TIMER", "").lower()
        if timer_env == "globaltimer":
            self._use_global_timer = True
        elif timer_env == "cuda_event":
            self._use_global_timer = False
        else:
            self._use_global_timer = is_confidential_compute()

        if self._use_global_timer:
            self._record_global_timer = get_globaltimer_kernel()
            if self._record_global_timer is None:
                # Fallback to cudaEvent if the globaltimer kernel build failed.
                self._use_global_timer = False
                if timer_env != "cuda_event":
                    logger.warning(
                        "[Autotuner] globaltimer kernel unavailable; falling back "
                        "to cudaEvent timing. Under Confidential Computing this "
                        "timing may be unreliable and can degrade tactic selection."
                    )
        else:
            self._record_global_timer = None

        logger.debug(f"[Autotuner] use_global_timer: {self._use_global_timer}")

    def _get_override_stack(self) -> OverrideStack:
        """Return the per-thread override stack, creating it on first access."""
        local = self._override_local
        if not hasattr(local, "stack"):
            local.stack = OverrideStack()
        return local.stack

    def _get_moe_search_stack(self) -> list[str]:
        """Return this thread's MoE search strategies, separate from overrides."""
        local = self._override_local
        if not hasattr(local, "moe_search_stack"):
            local.moe_search_stack = []
        return local.moe_search_stack

    def _get_max_candidates_stack(self) -> list[int | None]:
        """Return this thread's candidate-budget stack."""
        local = self._override_local
        if not hasattr(local, "max_candidates_stack"):
            local.max_candidates_stack = []
        return local.max_candidates_stack

    def _get_tactic_overrides_stack(self) -> list[_TacticOverrideTable]:
        """Return this thread's context-scoped tactic-override stack."""
        local = self._override_local
        if not hasattr(local, "tactic_overrides_stack"):
            local.tactic_overrides_stack = []
        return local.tactic_overrides_stack

    def _get_active_tuning_op_stack(self) -> list[str]:
        """Return active outer tuning ops discovering candidates on this thread."""
        local = self._override_local
        if not hasattr(local, "active_tuning_op_stack"):
            local.active_tuning_op_stack = []
        return local.active_tuning_op_stack

    def _outer_tuning_op_name(self) -> str | None:
        stack = getattr(self._override_local, "active_tuning_op_stack", None)
        return stack[-1] if stack else None

    @contextlib.contextmanager
    def _active_tuning_op_scope(self, custom_op: str):
        """Track an outer op while its runner enumerates/ranks child stage candidates."""
        stack = self._get_active_tuning_op_stack()
        stack.append(custom_op)
        try:
            yield
        finally:
            stack.pop()

    def _has_active_tactic_overrides(self) -> bool:
        """Fast check for whether any env or context-scoped overrides exist."""
        if self._env_tactic_overrides is not None:
            return True
        return bool(getattr(self._override_local, "tactic_overrides_stack", None))

    def _active_tactic_override_tables(self) -> tuple[_TacticOverrideTable, ...]:
        """Active override tables: innermost ``autotune(tactic_overrides=...)`` first, then ``FLASHINFER_TACTIC_OVERRIDES``."""
        stack = getattr(self._override_local, "tactic_overrides_stack", None)
        env_table = self._env_tactic_overrides
        if not stack:
            return (env_table,) if env_table is not None else ()
        if env_table is None:
            return tuple(reversed(stack))
        return (*reversed(stack), env_table)

    def _tactic_override_selects_runner(self, runner_class_name: str) -> bool:
        return any(
            runner_class_name in table.runner_names
            for table in self._active_tactic_override_tables()
        )

    @staticmethod
    def _legacy_override_keys(
        runners: list[TunableRunner],
        runner_keys: list[tuple[int, ProfilingCacheKey]],
        inputs: list[torch.Tensor] | None,
    ) -> list[tuple[int, ProfilingCacheKey]]:
        if inputs is None:
            return []
        legacy_keys: list[tuple[int, ProfilingCacheKey]] = []
        for r_id, cache_key in runner_keys:
            legacy = getattr(runners[r_id], "legacy_cache_key_extras", None)
            if legacy is None:
                continue
            for extras in legacy(inputs):
                if extras != cache_key.extras:
                    legacy_keys.append((r_id, replace(cache_key, extras=extras)))
        return legacy_keys

    def _lookup_tactic_override(
        self,
        custom_op: str,
        runners: list[TunableRunner],
        runner_keys: list[tuple[int, ProfilingCacheKey]],
        inputs: list[torch.Tensor] | None,
        *,
        blocked: Callable[[str, Any], bool],
        rejections: list[str] | None,
        validation_profile: OptimizationProfile | None = None,
    ) -> tuple[int, str, Any, str] | None:
        """Return ``(r_id, runner_name, tactic, source)`` for the highest-priority valid override.

        Active override tables are searched innermost-first
        (``autotune(tactic_overrides=...)`` before ``FLASHINFER_TACTIC_OVERRIDES``),
        and within each table by descending specificity; an inner table's broad
        ``(op, runner)`` pin therefore overrides an outer table's exact-profile pin.
        While discovering candidates for an enclosing compound op, stage-level
        overrides are skipped with a one-time warning instead of raising.
        """
        outer_op = self._outer_tuning_op_name()
        if outer_op is not None:
            warn_key = (outer_op, custom_op)
            if warn_key not in self._warned_nested_stage_overrides:
                legacy_keys: list[tuple[int, ProfilingCacheKey]] | None = None
                for table in self._active_tactic_override_tables():
                    if legacy_keys is None and (
                        table.exact_file_keys or table.exact_rules
                    ):
                        legacy_keys = self._legacy_override_keys(
                            runners, runner_keys, inputs
                        )
                    for _, cache_key, _, _ in _iter_tactic_override_candidates(
                        table, runner_keys, legacy_keys or ()
                    ):
                        self._warned_nested_stage_overrides.add(warn_key)
                        logger.warning(
                            f"[Autotuner]: Ignoring tactic override for nested "
                            f"stage op '{custom_op}' "
                            f"(runner={cache_key.runner_class_name}, "
                            f"source={table.source}) while tuning '{outer_op}'. "
                            f"Pin the outer op '{outer_op}' instead."
                        )
                        return None
            return None

        legacy_runner_keys: list[tuple[int, ProfilingCacheKey]] | None = None
        for table in self._active_tactic_override_tables():
            if legacy_runner_keys is None and (
                table.exact_file_keys or table.exact_rules
            ):
                legacy_runner_keys = self._legacy_override_keys(
                    runners, runner_keys, inputs
                )
            for (
                r_id,
                cache_key,
                stored_tactic,
                is_legacy,
            ) in _iter_tactic_override_candidates(
                table, runner_keys, legacy_runner_keys or ()
            ):
                runner_name = cache_key.runner_class_name
                if blocked(runner_name, stored_tactic):
                    continue
                if not self._tactic_still_valid(
                    runners[r_id],
                    inputs,
                    stored_tactic,
                    custom_op,
                    "tactic override",
                    legacy_key=is_legacy,
                    validation_profile=validation_profile,
                ):
                    if rejections is not None and "invalid_tactic" not in rejections:
                        rejections.append("invalid_tactic")
                    continue
                tactic = stored_tactic
                if inputs is not None and runners[r_id].can_resolve_tactic(
                    inputs, stored_tactic
                ):
                    try:
                        tactic = runners[r_id].resolve_tactic_for_profile(
                            inputs, stored_tactic, validation_profile
                        )
                    except Exception:
                        continue
                    if blocked(runner_name, tactic):
                        continue
                return r_id, runner_name, tactic, table.source
        return None

    @property
    def _effective_moe_search_strategy(self) -> str:
        """Inherit the enclosing strategy, using exhaustive outside contexts."""
        stack = self._get_moe_search_stack()
        return stack[-1] if stack else _default_moe_search_strategy()

    @property
    def _effective_measure_policy(self):
        """Active autotune_v2 measurement policy for this thread, or ``None``."""
        return self._v2_local.measure

    def _apply_measure_policy(
        self, tuning_config: TuningConfig, policy
    ) -> TuningConfig:
        """Return a TuningConfig with profiling-behavior fields overridden by
        the measurement policy (``None`` policy fields inherit the op's).
        Identity-cached like ``_apply_tuning_overrides``; never affects the
        normalized profile, so the policy stays out of per-op cache keys.
        """
        use_cuda_graph = (
            tuning_config.use_cuda_graph
            if policy.use_cuda_graph is None
            else policy.use_cuda_graph
        )
        use_cold_l2 = (
            tuning_config.use_cold_l2_cache
            if policy.cold_l2 is None
            else policy.cold_l2
        )
        individual_timing = (
            tuning_config.use_cuda_graph_individual_timing
            if policy.graph_timing is None
            else policy.graph_timing == "individual"
        )
        # CUPTI owns per-invocation measurement, including its event fallback.
        if policy.timer == "cupti":
            individual_timing = False
        if (
            use_cuda_graph == tuning_config.use_cuda_graph
            and use_cold_l2 == tuning_config.use_cold_l2_cache
            and individual_timing == tuning_config.use_cuda_graph_individual_timing
        ):
            return tuning_config

        per_config = self._measure_config_cache.get(tuning_config)
        cache_key = (use_cuda_graph, use_cold_l2, individual_timing)
        if per_config is not None and cache_key in per_config:
            return per_config[cache_key]

        new_config = replace(
            tuning_config,
            use_cold_l2_cache=use_cold_l2,
            use_cuda_graph=use_cuda_graph,
            use_cuda_graph_individual_timing=individual_timing,
        )
        self._measure_config_cache.setdefault(tuning_config, {})[cache_key] = new_config
        return new_config

    def _tactic_still_valid(
        self,
        runner: TunableRunner,
        inputs,
        tactic: Any,
        custom_op: str,
        source: str | None,
        *,
        legacy_key: bool = False,
        validation_profile: OptimizationProfile | None = None,
    ) -> bool:
        """Runner-contract revalidation of a cached (on-disk) tactic.

        Runners may expose an optional cheap check
        ``validate_tactic(inputs, tactic) -> bool`` (the CUTLASS
        ``isValidConfig`` pattern).  A tactic that fails it is treated as a
        loud cache miss instead of becoming a silent different kernel or an
        execute-time crash (the "plan rejected at execute, server dead"
        class). Runners without a validator are trusted as before.

        During profile reuse, shape-aware runners may instead expose
        ``validate_tactic_for_profile(inputs, tactic, profile)``. This avoids
        checking a bucket's tactic against the original caller's row count.
        Other validators continue receiving the original inputs unchanged.
        Legacy key aliases require a runner validator for the current inputs.
        """
        validate_profile = (
            getattr(runner, "validate_tactic_for_profile", None)
            if validation_profile is not None and not legacy_key
            else None
        )
        validate = getattr(
            runner,
            "validate_cached_tactic" if legacy_key else "validate_tactic",
            None,
        )
        if validate_profile is None and validate is None:
            return not legacy_key
        try:
            ok = bool(
                validate_profile(inputs, tactic, validation_profile)
                if validate_profile is not None
                else validate(inputs, tactic)
            )
        except Exception:
            ok = False
        if not ok and source is not None:
            key = (custom_op, runner.__class__.__name__, source)
            if key not in self._logged_invalid_tactic:
                self._logged_invalid_tactic.add(key)
                logger.warning(
                    f"[Autotuner]: cached tactic {tactic!r} for {custom_op} "
                    f"(runner={runner.__class__.__name__}, source={source}) "
                    f"failed revalidation; treating as a cache miss."
                )
        return ok

    def _rejected_bucket(self, identity, ranks, *, create=False):
        if ranks is None:
            buckets, key = self._rejected_file_keys, identity
        else:
            buckets, key = self._group_rejected_file_keys, (identity, ranks)
        return buckets.setdefault(key, set()) if create else buckets.get(key)

    def _excluded_bucket(self, identity, ranks, *, create=False):
        if ranks is None:
            buckets, key = self._excluded_file_keys, identity
        else:
            buckets, key = self._group_excluded_file_keys, (identity, ranks)
        return buckets.setdefault(key, set()) if create else buckets.get(key)

    @staticmethod
    def _scoped_keys(common, groups, identity, ranks):
        shared = common.get(identity, ())
        if ranks is None:
            return shared
        group = groups.get((identity, ranks), ())
        return group.union(shared) if group and shared else group or shared

    def _rejected_keys(self, identity, ranks):
        return self._scoped_keys(
            self._rejected_file_keys, self._group_rejected_file_keys, identity, ranks
        )

    def _excluded_keys(self, identity, ranks):
        return self._scoped_keys(
            self._excluded_file_keys, self._group_excluded_file_keys, identity, ranks
        )

    def _loaded_entries_for(
        self, abs_path: str, ranks: tuple[int, ...] | None, *, create: bool = False
    ) -> dict[str, Any]:
        if ranks is None:
            if create:
                return self._loaded_file_entries.setdefault(abs_path, {})
            return self._loaded_file_entries.get(abs_path, {})
        key = abs_path, ranks
        if create:
            return self._group_loaded_file_entries.setdefault(key, {})
        return self._group_loaded_file_entries.get(key, {})

    def _file_record(self, file_key: str, ranks: tuple | None):
        """Resolve a workspace override, then the process-wide v1 entry."""
        if ranks is not None:
            record = self._group_file_configs.get(ranks, {}).get(file_key)
            if record is not None:
                return record
        if file_key in self._file_configs:
            return (
                *self._file_configs[file_key],
                self._file_config_policies.get(file_key),
                self._file_config_selections.get(file_key),
            )
        return None

    def _drop_blocklisted_file_configs(
        self, source: str, keys: Iterable[str] | None = None, ranks: tuple | None = None
    ) -> int:
        """Forget loaded cache-file entries whose tactic is blocklisted.

        A cache file tuned before a tactic was added to the tactics blocklist
        still records that tactic as the winner.  Serving it would defeat the
        blocklist, so such entries are dropped and become cache misses: they
        are re-profiled (without the listed tactics) inside a tuning context
        and fall back to the runner's default tactic otherwise.  The dropped
        keys are remembered so a later lookup reports the miss as
        ``blocklisted_tactic`` and so :meth:`save_configs` does not write the
        on-disk entry back while its tactic is still blocklisted.  Returns the
        number of entries dropped.

        ``keys`` restricts the sweep to those cache-file keys (used by
        :meth:`load_configs` to count and attribute only the entries one call
        loaded); by default every loaded entry is checked.  ``source`` names
        where the dropped entries came from in the warning.
        """
        blocklist = self._blocklist
        if not blocklist.is_loaded:
            return 0
        dropped = 0
        with self._lock:
            entries = (
                self._file_configs
                if ranks is None
                else self._group_file_configs.get(ranks, {})
            )
            if not entries:
                return 0
            candidates = entries if keys is None else keys
            for file_key in self._blocklisted_keys_in(entries, candidates):
                del entries[file_key]
                if ranks is None:
                    self._file_config_policies.pop(file_key, None)
                    self._file_config_selections.pop(file_key, None)
                self._blocklisted_file_keys.add(file_key)
                dropped += 1
        if dropped:
            logger.warning(
                f"[Autotuner]: Dropped {dropped} cached config(s) from {source} "
                f"whose tactic is in the tactics blocklist "
                f"({blocklist.loaded_path}). They will be re-tuned when "
                "autotuning is enabled."
            )
        return dropped

    def _blocklisted_keys_in(
        self, entries: Mapping[str, tuple], keys: Iterable[str]
    ) -> list[str]:
        """Return the *keys* whose ``entries`` tactic is in the blocklist.

        ``entries`` maps cache-file keys to ``(runner_name, tactic, ...)``; keys
        missing from it are ignored.  Does not take the lock.
        """
        blocklist = self._blocklist
        if not blocklist.is_loaded:
            return []
        keys = list(keys)
        hits: list[str] = []
        for op_key in blocklist.summary():
            # Blocklist keys are "custom_op::RunnerClass"; custom_op may
            # itself contain "::" (e.g. "flashinfer::op"), the class name
            # cannot.  file_key is str((custom_op, runner_class, ...)).
            if "::" not in op_key:
                continue
            custom_op, runner_name = op_key.rsplit("::", 1)
            prefix = f"({custom_op!r}, {runner_name!r}, "
            for file_key in keys:
                if not file_key.startswith(prefix):
                    continue
                entry = entries.get(file_key)
                if entry is None:
                    continue
                stored_runner, tactic = entry[:2]
                if stored_runner == runner_name and blocklist.is_blocked(
                    custom_op, runner_name, tactic
                ):
                    hits.append(file_key)
        return hits

    @property
    def _active_managed_store(self):
        """The store lookups/publishes target right now.

        Inside an autotune_v2 context this is that context's store (``None``
        when entered with ``persistent_cache=False`` — disk forbidden for
        the context even if an ambient store is attached).  Outside any
        context it is the process ambient store, so bare serving keeps
        working after warmup exits.
        """
        local = self._v2_local
        if local.active:
            return local.store
        return self._managed_cache

    @property
    def has_managed_store(self) -> bool:
        """Whether lookups currently use an attached autotune_v2 store."""
        return self._active_managed_store is not None

    @property
    def disk_cache_enabled(self) -> bool:
        """Whether the caller permits persistence, including compatibility files."""
        return not self._in_v2_context or self.has_managed_store

    def get_served_cache_token(
        self,
        custom_op: str,
        group: "torch.distributed.ProcessGroup | tuple[int, ...] | None" = None,
    ) -> tuple:
        """Identity for callers caching an operation's launch configurations.

        Store switches, tactic override scopes and invalidations must be
        coordinated across ranks before resuming collective operations.
        """
        ranks = _collective_ranks(group)
        # Prepared capture lookups stay lock-free unless GC deferred work.
        if self._stale_runner_alias_refs:
            with self._lock:
                self._drain_stale_runner_alias_refs()
        # Reattaching the same store on just one rank must keep prepared
        # launches warm. A new store may have different memos at the same path.
        base_identity = self._winner_cache_identity()
        store = self._active_managed_store
        identity = (
            (base_identity, store._token_id) if store is not None else base_identity
        )
        local = self._v2_local
        replay_state: bool | tuple = self.disk_cache_enabled
        if local.replay_report is not None or local.strict_replay:
            # Strict hits must also satisfy the current profiling policy.
            replay_state = (
                replay_state,
                local.strict_replay,
                local.replay_frame_id,
                self._override_cuda_graph_profile_replays
                if local.strict_replay
                else None,
                local.strict_replay and autotune_max_candidates() is None,
            )
        return (
            identity,
            self._isolate_legacy_configs,
            self._cache_epoch,
            # Group lookups can also serve unscoped records for this op.
            self._served_epochs.get((None, custom_op), 0),
            0 if ranks is None else self._served_epochs.get((ranks, None), 0),
            0 if ranks is None else self._served_epochs.get((ranks, custom_op), 0),
            self._override_local.tactic_override_scope,
            replay_state,
        )

    def _invalidate_served_configs(
        self, ranks: tuple[int, ...] | None, custom_op: str | None = None
    ) -> None:
        if ranks is None and custom_op is None:
            self._cache_epoch += 1
        else:
            scope = ranks, custom_op
            self._served_epochs[scope] = self._served_epochs.get(scope, 0) + 1

    @contextlib.contextmanager
    def managed_tuning(self):
        """Keep legacy hits out of managed measurement and its durability check."""
        local = self._v2_local
        previous = local.managed_only
        local.managed_only = True
        try:
            yield
        finally:
            local.managed_only = previous

    def ensure_managed_winner(
        self,
        custom_op: str,
        runner: TunableRunner,
        inputs: list[torch.Tensor],
        tuning_config: TuningConfig,
    ) -> str | None:
        """Return the covered key, checking durability for full managed runs."""
        with self._lock:
            store = self._active_managed_store
            if store is None or custom_op in self._effective_skip_ops:
                return None
            key = self._get_cache_key(
                custom_op,
                runner,
                self._get_input_sizes(inputs),
                tuning_config,
                runner.get_cache_key_extras(inputs),
            )
            # Declarative pins bypass measurement and must never be published.
            if (
                self._has_active_tactic_overrides()
                and self._lookup_tactic_override(
                    custom_op,
                    [runner],
                    [(0, key)],
                    inputs,
                    blocked=lambda name, tactic: self._blocklist.is_blocked(
                        custom_op, name, tactic
                    ),
                    rejections=None,
                )
                is not None
            ):
                return None
            if self._v2_local.provisional is not None:
                return key.file_key
            identity = self._winner_cache_identity()
            winner = self._winner_partition(identity).get(key)
            if winner is None:
                # A fallback without a measured record must never reach disk.
                raise ValueError(f"no managed winner for {key.file_key}")
            candidates = self._profiling_cache_candidates.get((identity, key))
            record = _ManagedCacheRecord(
                key.runner_class_name,
                _tactic_to_json(winner[0]),
                self._profiling_cache_policies.get((identity, key)),
                candidates.file_keys if candidates is not None else None,
            )
            store._ensure_persisted(key.key_fields, record)
            # A retry can repair a failed publish using the in-memory winner.
            self._clear_rejected_profile(identity, key)
            memo = (str(store.root), store.env_hash, key.key_fields)
            self._managed_decoded[memo] = record._replace(tactic=winner[0])
            return key.file_key

    @contextlib.contextmanager
    def _suppress_managed_publish(self):
        """Keep provisional winners in the active partition without changing disk."""
        local = self._v2_local
        previous = local.provisional
        winners: dict[tuple, tuple] = {}
        local.provisional = winners
        try:
            yield
        finally:
            local.provisional = previous
            # Wait for choose_one's policy check, then mark only our own
            # winners for remeasurement. Another thread may have replaced one.
            with self._lock:
                for policy_key, winner in winners.items():
                    if policy_key not in self._profiling_cache_policies:
                        continue
                    identity, key = policy_key
                    if self._winner_partition(identity).get(key) is winner:
                        self._profiling_cache_policies[policy_key] = None

    def get_served_configs(
        self,
        custom_op: str,
        *,
        group: Optional["torch.distributed.ProcessGroup"] = None,
    ) -> dict[str, tuple[str, Any]]:
        """Snapshot tuned entries by file key in replay precedence order.

        Includes memory, user-loaded files and the active managed store.
        Input-dependent validation and descriptor resolution remain the job
        of :meth:`search_cache`. Bundled defaults and declarative overrides
        are not tuned entries.
        """
        result: dict[str, tuple[str, Any]] = {}
        ranks = _collective_ranks(group)
        prefix = f"({custom_op!r}, "

        def include(key: str, runner: str, tactic: Any) -> None:
            if key in result or not key.startswith(f"{prefix}{runner!r}, "):
                return
            tactic = _json_to_tactic(tactic)
            if not self._blocklist.is_blocked(custom_op, runner, tactic):
                result[key] = (runner, tactic)

        with self._lock:
            identity = self._winner_cache_identity()
            winners: dict = (
                self.profiling_cache
                if identity is None
                else (self._winner_partitions.get(identity) or {})
            )
            for key, winner in reversed(winners.items()):
                if (
                    key.custom_op == custom_op
                    and (ranks is None or key.collective_ranks == ranks)
                    and not self._is_provisionally_superseded(identity, key, winner)
                ):
                    include(key.file_key, key.runner_class_name, winner[0])

            rejected = self._rejected_keys(identity, ranks)
            if not self._isolate_legacy_configs:
                sources = (
                    reversed(self._group_file_configs.items())
                    if ranks is None
                    else ((ranks, self._group_file_configs.get(ranks, {})),)
                )
                for src_ranks, source in (*sources, (ranks, self._file_configs)):
                    excluded = self._excluded_keys(identity, src_ranks)
                    skipped = self._rejected_keys(identity, src_ranks)
                    for file_key, entry in source.items():
                        if (
                            file_key.startswith(prefix)
                            and file_key not in excluded
                            and file_key not in skipped
                        ):
                            include(file_key, entry[0], entry[1])

            store = self._active_managed_store
            if store is not None:
                # clear_cache() leaves the store attached but drops its memos.
                _hydrate_from_store(self, store)
                for (root, env, fields), record in self._managed_decoded.items():
                    if (root, env) == identity and fields[:1] == (custom_op,):
                        file_key = str(fields)
                        if file_key not in rejected:
                            include(file_key, record.runner, record.tactic)
                for file_key, record in store._hits.items():
                    if file_key.startswith(prefix) and file_key not in rejected:
                        include(file_key, record.runner, record.tactic)
                # Pin lazy hits and misses exactly as search_cache will see
                # them. A writer may have replaced or retired a file since attach.
                for file_key in list(store._unpreloaded_hits):
                    if (
                        file_key.startswith(prefix)
                        and file_key not in result
                        and file_key not in rejected
                    ):
                        current = store._lookup_record(file_key)
                        if current is not None:
                            include(file_key, current.runner, current.tactic)
        return result

    def _has_tune_data(self, custom_op: str) -> bool:
        """Whether ``choose_one`` could return anything but the fallback for ``custom_op``.

        A conservative precondition for callers that would otherwise pay the
        lookup for an op nothing tuned: True in tuning mode, under replay
        diagnostics, with a managed store attached, with bundled configs
        enabled, with user-loaded configs present, or when an in-memory winner
        partition holds an entry of the op.  False means every source
        :meth:`search_cache` consults is empty for the op, so the lookup would
        fall back to ``(runners[0], -1)``.  The in-memory scan is memoised per
        op for the current ``_dirty_seq`` (every publication bumps it).
        """
        local = self._v2_local
        if (
            self.is_tuning_mode
            or local.replay_report is not None
            or local.strict_replay
            or self._active_managed_store is not None
            or self._file_configs
            or self._group_file_configs
            or self._has_active_tactic_overrides()
            or os.environ.get("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0") == "1"
        ):
            return True
        seq = self._dirty_seq
        memo = self._tune_data_memo.get(custom_op)
        if memo is not None and memo[0] == seq:
            return memo[1]
        with self._lock:
            found = any(k.custom_op == custom_op for k in self.profiling_cache) or any(
                k.custom_op == custom_op
                for part in self._winner_partitions.values()
                for k in part
            )
            self._tune_data_memo[custom_op] = (seq, found)
        return found

    @property
    def _in_v2_context(self) -> bool:
        """Whether an autotune_v2 context is open on this thread."""
        return self._v2_local.active

    @property
    def _isolate_legacy_configs(self) -> bool:
        """Managed tuning and identified context scopes use their own winners."""
        local = self._v2_local
        return local.managed_only or (
            local.active
            and local.cache_scope == "context"
            and self._winner_cache_identity() is not None
        )

    def _winner_cache(self) -> _WinnerSourceDict:
        """In-memory winner-cache partition for the active MEASUREMENT identity.

        Winners must only be served under the identity they were tuned for
        (a graph-timed winner is not an eager winner; root A's winners are
        not root B's):

        - a targeted (context) or ambient store -> partition by that
          store's ``(root, env_hash)`` — the measurement policy is already
          part of the env hash;
        - no store but an explicit MeasurementPolicy -> partition by the
          policy's manifest fields;
        - otherwise (pure v1 flows) -> the plain v1 ``profiling_cache``
          (byte-identical legacy behavior, and what v1 ``save_configs``
          serializes).

        Bare serving thus reads the AMBIENT store's partition — never a
        stale winner tuned under a different identity that happens to sit
        in legacy memory — and switching ``cache_root`` repopulates instead
        of silently reusing the old root's winners.
        """
        return self._winner_partition(self._winner_cache_identity())

    def _winner_partition(self, key: tuple | None) -> _WinnerSourceDict:
        """The :meth:`_winner_cache` partition for an already-resolved identity."""
        if key is None:
            return self.profiling_cache
        part = self._winner_partitions.get(key)
        if part is None:
            part = self._winner_partitions[key] = _WinnerSourceDict(track_aliases=True)
        return part

    def _winner_cache_identity(self) -> tuple | None:
        store = self._active_managed_store
        if store is not None:
            try:
                return store._cache_identity
            except AttributeError:
                return (str(store.root), store.env_hash)
        policy = self._effective_measure_policy
        fields = tuple(sorted(policy.manifest_fields().items())) if policy else ()
        return ("__policy__", *fields) if fields else None

    def _ranked_cache(self) -> dict:
        """Shortlists share the winner's store/policy ownership."""
        identity = self._winner_cache_identity()
        if identity is None:
            return self._ranked_tactics_cache
        return self._ranked_tactics_partitions.setdefault(identity, {})

    def _get_skip_ops_stack(self) -> list[frozenset[str]]:
        """Return the per-thread skip_ops stack, creating it on first access."""
        local = self._skip_ops_local
        if not hasattr(local, "stack"):
            local.stack = []
        return local.stack

    @property
    def _effective_skip_ops(self) -> frozenset[str]:
        """Cumulative union of all skip_ops from the current thread's stack."""
        stack = self._get_skip_ops_stack()
        return stack[-1] if stack else _NO_SKIP_OPS

    @property
    def _tuning_overrides_active(self) -> bool:
        """Whether an active override changes the ``TuningConfig``."""
        stack = self._get_override_stack()
        if not stack:
            return False
        buckets, round_up, profile_replays, _ = stack[-1]
        return buckets is not None or round_up or profile_replays is not None

    @property
    def _override_tuning_buckets(self) -> tuple[int, ...] | None:
        """Currently active tuning-bucket override for this thread, or ``None``."""
        stack = self._get_override_stack()
        if stack:
            return stack[-1][0]
        return None

    @property
    def _override_round_up(self) -> bool:
        """Whether the current thread's active override requests round-up semantics."""
        stack = self._get_override_stack()
        if stack:
            return stack[-1][1]
        return False

    @property
    def _override_cuda_graph_profile_replays(self) -> Optional[int]:
        """Active CUDA graph profile-replay override, or ``None``."""
        stack = self._get_override_stack()
        if stack:
            return stack[-1][2]
        return None

    @property
    def _tie_tolerance(self) -> float:
        """Active ``autotune(tie_tolerance=...)``; ``0`` keeps the fastest."""
        stack = self._get_override_stack()
        return (stack[-1][3] or 0.0) if stack else 0.0

    @classmethod
    def get(cls):
        # Double-checked locking for thread-safe singleton creation
        if cls._instance is None:
            with cls._class_lock:
                if cls._instance is None:
                    cls._instance = AutoTuner()
        return cls._instance

    def get_effective_map_to_tuning_buckets(
        self,
        tuning_config: "TuningConfig",
        spec_idx: int = 0,
    ) -> Callable[[int], int]:
        """Return the currently effective ``map_to_tuning_buckets`` callable.

        Reflects any active ``autotune(tuning_buckets=..., round_up=...)``
        overrides on the current thread.  When no override is active,
        returns
        ``tuning_config.dynamic_tensor_specs[spec_idx].map_to_tuning_buckets``
        unchanged.

        Runners that have their own internal bucketing (e.g. cuDNN's
        override-shape ``cache_m``) should call this so their bucket
        function matches what the autotuner uses for cache lookup;
        otherwise a tactic profiled under one bucket scheme can be
        applied at runtime under a different one, with subtly wrong
        results.

        Args:
            tuning_config: The default ``TuningConfig`` the runner would
                pass to ``choose_one``.
            spec_idx: Index into ``tuning_config.dynamic_tensor_specs``
                whose mapper to return.  Defaults to 0 (single dynamic
                dimension, the common case).

        Returns:
            A callable ``int -> int`` mapping a runtime size to the
            currently effective bucket value.
        """
        with self._lock:
            if self._override_tuning_buckets is not None or self._override_round_up:
                tuning_config = self._apply_tuning_overrides(tuning_config)
        return tuning_config.dynamic_tensor_specs[spec_idx].map_to_tuning_buckets

    def may_select_runner_class(self, runner_class_name: str) -> bool:
        """Whether :meth:`choose_one` can now select a runner of this class
        other than as the untuned fallback ``runners[0]``.

        True in tuning mode; while a managed ``autotune_v2`` store is active
        (its entries are read lazily from disk, so they are not scanned); and
        when a winner source holds an entry of the class: the in-memory winners
        of any store or policy partition, the configs of :meth:`load_configs`
        or ``autotune(cache=...)``, or, with
        ``FLASHINFER_AUTOTUNER_LOAD_FROM_FILE=1``, the bundled configs.

        While it is False, an op may leave an optional runner that is never
        ``runners[0]`` out of its list: no lookup could select that runner, so
        the call selects as if it were listed. The scan of the in-memory
        sources is memoized per winner-source generation, so outside tuning
        this check is a few attribute reads until a source changes.
        """
        if self.is_tuning_mode or self._active_managed_store is not None:
            return True
        if self._tactic_override_selects_runner(runner_class_name):
            return True
        generation, names = self._runner_class_names_memo
        if generation != _winner_sources_generation:
            with self._lock:
                # Read the generation before the scan: a mutation the scan
                # misses advances it afterwards, so the next call rescans.
                generation = _winner_sources_generation
                found: set[Any] = set()
                for partition in (
                    self.profiling_cache,
                    *self._winner_partitions.values(),
                ):
                    found.update(
                        getattr(key, "runner_class_name", None) for key in partition
                    )
                found.update(value[0] for value in self._file_configs.values())
                for entries in self._group_file_configs.values():
                    found.update(value[0] for value in entries.values())
                names = frozenset(found)
                self._runner_class_names_memo = (generation, names)
        if runner_class_name in names:
            return True
        # The environment check first: without it the bundled configs are
        # never read, so their modules are not imported.
        return os.environ.get(
            "FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0"
        ) == "1" and _bundled_configs_hold_runner_class(runner_class_name)

    def search_cache(
        self,
        custom_op: str,
        runners: list[TunableRunner],
        input_shapes: tuple[tuple[int, ...], ...],
        tuning_config: TuningConfig,
        inputs: list[torch.Tensor] | None = None,
        *,
        require_profiling_policy: bool = False,
        profiling_candidates: _ProfilingCandidates | None = None,
        validation_profile: OptimizationProfile | None = None,
    ) -> tuple[bool, int, Any, OptimizationProfile | None]:
        """Search for cached profiling results matching the current configuration.

        Searches the following sources in priority order:
            0. Declarative tactic overrides (via autotune(tactic_overrides=...)
               or FLASHINFER_TACTIC_OVERRIDES)
            1. In-memory profiling_cache (from live autotuning in the current process)
            2. User-loaded configs (via load_configs() or autotune(cache=...))
            2.5. Managed v2 store (via autotune_v2())
            3. Bundled package configs (legacy .py files)
            4. Fallback tactic (-1)

        Args:
            custom_op (str): The name of the custom operation to be tuned
            runners (List[TunableRunner]): List of candidate implementations to profile
            input_shapes (Tuple[torch.Size]): Shapes of the input tensors
            tuning_config (TuningConfig): Tuning configuration
            inputs (Optional[List[torch.Tensor]]): Raw input tensors, used to compute
                per-runner cache key extras via get_cache_key_extras().
            require_profiling_policy (bool): Require matching managed provenance
                when choose_one can profile and when selecting its resulting winner.
                Lookup-only callers leave this False, even inside tuning contexts.
                Legacy v1 policy checks are unchanged.
            profiling_candidates: Require coverage of these runners during tuning.
            validation_profile: Bucket being reused during profiling. Enables
                an optional profile-aware validator without synthesizing tensors;
                runtime lookups leave this unset.

        Returns:
            A tuple containing:
            [is_cache_hit, runner_id, tactic, stored_profile]

        Note:
            A profiling lookup may combine a bucket's input_shapes with the
            caller's original inputs. Cache extras must be synthesis-invariant;
            see TunableRunner.get_cache_key_extras. validation_profile lets
            shape-aware validators use the bucket's dimensions while retaining
            the original tensors for other properties such as workspace capacity.
        """
        with self._lock:
            result = self._search_cache_impl(
                custom_op,
                runners,
                input_shapes,
                tuning_config,
                inputs,
                require_profiling_policy=require_profiling_policy,
                profiling_candidates=profiling_candidates,
                validation_profile=validation_profile,
            )
            return result

    def _cache_blocker(self, custom_op, rejections):
        def blocked(runner_name, tactic):
            if not self._blocklist.is_blocked(custom_op, runner_name, tactic):
                return False
            if rejections is not None and "blocklisted_tactic" not in rejections:
                rejections.append("blocklisted_tactic")
            return True

        return blocked

    def _search_cache_impl(
        self,
        custom_op: str,
        runners: list[TunableRunner],
        input_shapes: tuple[tuple[int, ...], ...],
        tuning_config: TuningConfig,
        inputs: list[torch.Tensor] | None = None,
        *,
        require_profiling_policy: bool = False,
        profiling_candidates: _ProfilingCandidates | None = None,
        nearest_profile: tuple[tuple[int, ...], ...] | None = None,
        validation_profile: OptimizationProfile | None = None,
        memory_only: bool = False,
        memory_hits: list[_MemoryHit] | None = None,
    ) -> tuple[bool, int, Any, OptimizationProfile | None]:
        """Search sources 0-4 of :meth:`search_cache` for one profile.

        The caller must hold ``self._lock``.

        ``nearest_profile``, when given, is used as the cache-key profile
        instead of the bucket-mapped ``input_shapes``. A multi-runner tuning
        lookup also requires the winner at the existing lookup precedence to
        cover every candidate. A later hit would leave replay using the earlier
        winner, so treat an uncovered winner as a miss.
        """
        report = self._v2_local.replay_report
        require_profiling_policy |= self._v2_local.strict_replay
        rejections: list[str] | None = [] if report is not None else None

        blocklist = self._blocklist
        blocked = None

        # 0. Declarative tactic overrides (highest precedence: explicit
        #    operator pins take priority over memory/file/managed caches
        #    and live profiling, while honoring blocklist and validation).
        winner_identity = self._winner_cache_identity()
        if memory_only and winner_identity is not None:
            winners = self._winner_partitions.get(winner_identity)
            if winners is None:
                return False, 0, -1, None
        else:
            winners = self._winner_partition(winner_identity)
        check_memory_policy = require_profiling_policy or (
            self.is_tuning_mode and self._active_managed_store is None
        )
        # A plain memory or override hit never reads the policies; the
        # later sources and the replay report do.
        policies_first = check_memory_policy or report is not None
        if policies_first:
            requested_policy = self._profiling_policy(tuning_config)
            default_policy = self._default_profiling_policy(tuning_config)
        runner_keys: list[tuple[int, ProfilingCacheKey]] = []
        if self._has_active_tactic_overrides():
            runner_keys = [
                (
                    r_id,
                    AutoTuner._get_cache_key(
                        custom_op,
                        r,
                        input_shapes,
                        tuning_config,
                        r.get_cache_key_extras(inputs) if inputs is not None else (),
                        nearest_profile=nearest_profile,
                    ),
                )
                for r_id, r in enumerate(runners)
            ]
            blocked = self._cache_blocker(custom_op, rejections)
            override_hit = self._lookup_tactic_override(
                custom_op,
                runners,
                runner_keys,
                inputs,
                blocked=blocked,
                rejections=rejections,
                validation_profile=validation_profile,
            )
            if override_hit is not None:
                r_id, runner_name, tactic, source = override_hit
                override_log_key = (custom_op, runner_name, source)
                if override_log_key not in self._logged_override_hits:
                    self._logged_override_hits.add(override_log_key)
                    logger.info(
                        f"[Autotuner]: Using tactic override for {custom_op} "
                        f"(runner={runner_name}, source={source})"
                    )
                if report is not None:
                    report._record(
                        custom_op,
                        input_shapes,
                        winner_identity,
                        status="hit",
                        source="override",
                        requested_policy=requested_policy,
                        runner=runner_name,
                        tactic=tactic,
                    )
                return True, r_id, tactic, None

        # 1. In-memory winners and provenance share the same partition.
        prebuilt_keys = bool(runner_keys)
        for r_id, r in enumerate(runners):
            if prebuilt_keys:
                cache_key = runner_keys[r_id][1]
            else:
                cache_key = AutoTuner._get_cache_key(
                    custom_op,
                    r,
                    input_shapes,
                    tuning_config,
                    r.get_cache_key_extras(inputs) if inputs is not None else (),
                    nearest_profile=nearest_profile,
                )
            entry = winners.get(cache_key)
            if entry is not None:
                if policies_first:
                    cached_policy = self._profiling_cache_policies.get(
                        (winner_identity, cache_key),
                        default_policy if winner_identity is None else None,
                    )
                if check_memory_policy and cached_policy != requested_policy:
                    if profiling_candidates is not None:
                        return False, 0, -1, None
                    if rejections is not None and "policy_mismatch" not in rejections:
                        rejections.append("policy_mismatch")
                    if not prebuilt_keys:
                        runner_keys.append((r_id, cache_key))
                    continue
                stored_tactic, stored_profile = entry
                if blocklist.is_blocked(custom_op, type(r).__name__, stored_tactic):
                    if (
                        rejections is not None
                        and "blocklisted_tactic" not in rejections
                    ):
                        rejections.append("blocklisted_tactic")
                    if not prebuilt_keys:
                        runner_keys.append((r_id, cache_key))
                    continue
                if not self._tactic_still_valid(
                    r,
                    inputs,
                    stored_tactic,
                    custom_op,
                    None if memory_only else "memory",
                    validation_profile=validation_profile,
                ):
                    if rejections is not None and "invalid_tactic" not in rejections:
                        rejections.append("invalid_tactic")
                    # Fall through: another runner, a disk source, or
                    # (in tuning mode) a re-profile may still serve.
                    if not prebuilt_keys:
                        runner_keys.append((r_id, cache_key))
                    continue
                tactic = stored_tactic
                if r.can_resolve_tactic(inputs, stored_tactic):
                    try:
                        tactic = r.resolve_tactic_for_profile(
                            inputs, stored_tactic, validation_profile
                        )
                    except Exception:
                        if not prebuilt_keys:
                            runner_keys.append((r_id, cache_key))
                        continue
                    if blocklist.is_blocked(custom_op, type(r).__name__, tactic):
                        if (
                            rejections is not None
                            and "blocklisted_tactic" not in rejections
                        ):
                            rejections.append("blocklisted_tactic")
                        if not prebuilt_keys:
                            runner_keys.append((r_id, cache_key))
                        continue
                if profiling_candidates is not None:
                    covered = self._profiling_cache_candidates.get(
                        (winner_identity, cache_key)
                    )
                    if covered is None or not covered.covers(profiling_candidates):
                        return False, 0, -1, None
                if memory_only:
                    if memory_hits is not None:
                        memory_hits.append((winner_identity, cache_key, entry, r))
                elif (
                    not winners._slow_alias_count
                    and not self._provisional_winners
                    and not self._partition_provisional_winners
                ):
                    # With a unique winner per slot, GC cannot change which
                    # alias is served. Defer callbacks until ownership matters.
                    vid = id(entry)
                    hit_entry = winners._hit_consumers.get(vid)
                    if hit_entry is None or hit_entry[2]() is not r:
                        try:
                            ref = weakref.ref(r)
                        except TypeError:
                            pass
                        else:
                            if hit_entry is None:
                                winners._hit_consumers[vid] = [
                                    cache_key,
                                    entry,
                                    ref,
                                    {id(r): ref},
                                    32,
                                ]
                            else:
                                hit_entry[2] = ref
                                consumers = hit_entry[3]
                                consumers[id(r)] = ref
                                if len(consumers) >= hit_entry[4]:
                                    for rid in [
                                        rid
                                        for rid, v in consumers.items()
                                        if v() is None
                                    ]:
                                        del consumers[rid]
                                    hit_entry[4] = max(32, len(consumers) * 2)
                else:
                    self._record_runner_alias(
                        winner_identity,
                        cache_key,
                        entry,
                        r,
                        provisional=self._is_provisional_winner(
                            winner_identity, cache_key, entry
                        ),
                    )
                if report is not None:
                    report._record(
                        custom_op,
                        input_shapes,
                        winner_identity,
                        status="hit",
                        source="memory",
                        requested_policy=requested_policy,
                        stored_policy=cached_policy,
                        runner=type(r).__name__,
                        tactic=tactic,
                    )
                return True, r_id, tactic, stored_profile
            if not prebuilt_keys:
                runner_keys.append((r_id, cache_key))

        if memory_only:
            # A speculative lookup must not load, promote or retire entries.
            return False, 0, -1, None

        if blocked is None:
            blocked = self._cache_blocker(custom_op, rejections)
        if not policies_first:
            requested_policy = self._profiling_policy(tuning_config)
            default_policy = self._default_profiling_policy(tuning_config)

        def persisted_keys():
            for r_id, key in runner_keys:
                yield r_id, key, key
            # Old keys are read-only replay aliases. New tuning and writes
            # always use the architecture-qualified key.
            if inputs is None or self.is_tuning_mode:
                return
            for r_id, key in runner_keys:
                legacy = getattr(runners[r_id], "legacy_cache_key_extras", None)
                if (
                    legacy is not None
                    and key.file_key
                    not in self._excluded_keys(winner_identity, key.collective_ranks)
                    and (
                        winner_identity is not None
                        or key.file_key not in self._invalidated_file_keys
                    )
                ):
                    for extras in legacy(inputs):
                        yield r_id, key, replace(key, extras=extras)

        # 2. User-loaded configs (from load_configs or autotune(cache=...)).
        #    Skipped wholesale when nothing was loaded, so the common
        #    serving path never builds a file_key string here.
        if (
            self._file_configs
            or self._group_file_configs
            or self._blocklisted_file_keys
        ) and not self._isolate_legacy_configs:
            for r_id, cache_key, stored_key in persisted_keys():
                file_key = stored_key.file_key
                if file_key in self._excluded_keys(
                    winner_identity, cache_key.collective_ranks
                ):
                    continue
                if self._rejected_file_keys or self._group_rejected_file_keys:
                    rejected = self._rejected_keys(
                        winner_identity, cache_key.collective_ranks
                    )
                    if file_key in rejected or cache_key.file_key in rejected:
                        continue
                ranks = cache_key.collective_ranks
                record = self._file_record(file_key, ranks)
                if record is None:
                    if (
                        file_key in self._blocklisted_file_keys
                        and rejections is not None
                        and "blocklisted_tactic" not in rejections
                    ):
                        # Dropped by load_configs (blocklist loaded first):
                        # report it like the late-blocklist drop below, not
                        # as an entry that was never tuned.
                        rejections.append("blocklisted_tactic")
                    continue
                retry_ranks = ranks
                while record is not None:
                    runner_name, tactic, policy, selection = record
                    if runner_name != runners[r_id].__class__.__name__:
                        if (
                            rejections is not None
                            and "runner_mismatch" not in rejections
                        ):
                            rejections.append("runner_mismatch")
                        break
                    if blocked(runner_name, tactic):
                        # The blocklist was loaded after this cache file
                        # (load_configs already drops listed entries).
                        from_group = (
                            retry_ranks is not None
                            and file_key
                            in self._group_file_configs.get(retry_ranks, {})
                        )
                        if retry_ranks is not None:
                            self._drop_blocklisted_file_configs(
                                "previously loaded cache files",
                                ranks=retry_ranks,
                            )
                        self._drop_blocklisted_file_configs(
                            "previously loaded cache files"
                        )
                        if not from_group:
                            break
                        retry_ranks = None
                        record = self._file_record(file_key, None)
                        continue
                    if (
                        self.is_tuning_mode
                        and (policy if policy is not None else default_policy)
                        != requested_policy
                    ):
                        if profiling_candidates is not None:
                            return False, 0, -1, None
                        break
                    if not self._tactic_still_valid(
                        runners[r_id],
                        inputs,
                        tactic,
                        custom_op,
                        "config file",
                        legacy_key=stored_key is not cache_key,
                        validation_profile=validation_profile,
                    ):
                        if (
                            rejections is not None
                            and "invalid_tactic" not in rejections
                        ):
                            rejections.append("invalid_tactic")
                        break
                    if (
                        profiling_candidates is not None
                        and not profiling_candidates.covered_by_file(
                            (selection or {}).get("candidate_keys")
                        )
                    ):
                        return False, 0, -1, None
                    log_key = (custom_op, runner_name)
                    if log_key not in self._logged_file_hits:
                        self._logged_file_hits.add(log_key)
                        logger.info(
                            f"[Autotuner]: Config cache hit for {custom_op} "
                            f"(runner={runner_name}, source=config file)"
                        )
                    if runners[r_id].can_resolve_tactic(inputs, tactic):
                        try:
                            tactic = runners[r_id].resolve_tactic_for_profile(
                                inputs, tactic, validation_profile
                            )
                        except Exception:
                            break
                        if blocked(runner_name, tactic):
                            break
                        # Keep the persisted descriptor as the legacy
                        # source; only this lookup uses its local form.
                    if report is not None:
                        report._record(
                            custom_op,
                            input_shapes,
                            winner_identity,
                            status="hit",
                            source="legacy",
                            requested_policy=requested_policy,
                            stored_policy=policy,
                            runner=runner_name,
                            tactic=tactic,
                        )
                    return True, r_id, tactic, None

        # 2.5 Managed v2 per-entry store (the active context's store, or
        #     the ambient attached store outside any context); decoded
        #     hits are memoized per store identity so the hot path
        #     re-reads neither the filesystem nor JSON.
        #     Design doc: docs/design_docs/autotuner_v2.md §2.4 -- a
        #     missing/malformed/key-mismatched entry is a MISS, never an
        #     error, and hits are memoized per store identity.
        managed_store = self._active_managed_store
        if managed_store is not None:
            store_id = (str(managed_store.root), managed_store.env_hash)
            for r_id, cache_key, stored_key in persisted_keys():
                if self._rejected_file_keys or self._group_rejected_file_keys:
                    rejected = self._rejected_keys(
                        winner_identity, cache_key.collective_ranks
                    )
                    if rejected and (
                        stored_key.file_key in rejected
                        or cache_key.file_key in rejected
                    ):
                        continue
                # Warm path: memoise on the cheap hashable key_fields
                # tuple, not the str() file_key, so steady-state serving
                # rebuilds no string.  file_key is materialised only on a
                # cold miss, to address the on-disk entry.
                memo_key = (*store_id, stored_key.key_fields)
                hit = self._managed_decoded.get(memo_key)
                if hit is None:
                    entry = managed_store._lookup_record(stored_key.file_key)
                    if entry is not None:
                        hit = entry._replace(tactic=_json_to_tactic(entry.tactic))
                        self._managed_decoded[memo_key] = hit
                if hit is None:
                    continue
                if (
                    require_profiling_policy
                    and hit.profiling_policy != requested_policy
                ):
                    if profiling_candidates is not None:
                        return False, 0, -1, None
                    if rejections is not None and "policy_mismatch" not in rejections:
                        rejections.append("policy_mismatch")
                    continue
                runner_name, tactic = hit.runner, hit.tactic
                if runner_name != runners[r_id].__class__.__name__:
                    if rejections is not None and "runner_mismatch" not in rejections:
                        rejections.append("runner_mismatch")
                    continue
                if blocked(runner_name, tactic):
                    continue
                if not self._tactic_still_valid(
                    runners[r_id],
                    inputs,
                    tactic,
                    custom_op,
                    "managed cache",
                    legacy_key=stored_key is not cache_key,
                    validation_profile=validation_profile,
                ):
                    if rejections is not None and "invalid_tactic" not in rejections:
                        rejections.append("invalid_tactic")
                    continue
                if (
                    profiling_candidates is not None
                    and not profiling_candidates.covered_by_file(hit.candidate_keys)
                ):
                    return False, 0, -1, None
                log_key = (custom_op, runner_name)
                if log_key not in self._logged_file_hits:
                    self._logged_file_hits.add(log_key)
                    logger.info(
                        f"[Autotuner]: Config cache hit for {custom_op} "
                        f"(runner={runner_name}, source=managed cache)"
                    )
                if runners[r_id].can_resolve_tactic(inputs, tactic):
                    try:
                        tactic = runners[r_id].resolve_tactic_for_profile(
                            inputs, tactic, validation_profile
                        )
                    except Exception:
                        continue
                if blocked(runner_name, tactic):
                    continue
                # This rank-local promotion reuses a served winner, even
                # with unknown policy. It must not advance the operation epoch.
                promoted = (tactic, None)
                winners[cache_key] = promoted
                if winner_identity is None:
                    self._provisional_winners.pop(cache_key, None)
                else:
                    self._partition_provisional_winners.pop(
                        (winner_identity, cache_key), None
                    )
                self._record_runner_alias(
                    winner_identity,
                    cache_key,
                    promoted,
                    runners[r_id],
                    provisional=False,
                )
                self._profiling_cache_policies[(winner_identity, cache_key)] = (
                    hit.profiling_policy
                )
                if hit.candidate_keys is not None:
                    self._profiling_cache_candidates[(winner_identity, cache_key)] = (
                        _ProfilingCandidates(None, hit.candidate_keys)
                    )
                else:
                    self._profiling_cache_candidates.pop(
                        (winner_identity, cache_key), None
                    )
                if report is not None:
                    report._record(
                        custom_op,
                        input_shapes,
                        winner_identity,
                        status="hit",
                        source="managed",
                        requested_policy=requested_policy,
                        stored_policy=hit.profiling_policy,
                        runner=runner_name,
                        tactic=tactic,
                    )
                return True, r_id, tactic, None

        # 3. Bundled package configs (legacy .py files)
        if (
            os.environ.get("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0") == "1"
            and not self.is_tuning_mode
            and not self._isolate_legacy_configs
        ):
            for r_id, cache_key, stored_key in persisted_keys():
                if stored_key.file_key in self._excluded_keys(
                    winner_identity, cache_key.collective_ranks
                ) or (
                    winner_identity is None
                    and stored_key.file_key in self._invalidated_file_keys
                ):
                    continue
                is_hit, _, file_tactic, _ = load_from_file(stored_key.file_key)
                if is_hit:
                    if blocked(type(runners[r_id]).__name__, file_tactic):
                        continue
                    if not self._tactic_still_valid(
                        runners[r_id],
                        inputs,
                        file_tactic,
                        custom_op,
                        "bundled config",
                        legacy_key=stored_key is not cache_key,
                        validation_profile=validation_profile,
                    ):
                        if (
                            rejections is not None
                            and "invalid_tactic" not in rejections
                        ):
                            rejections.append("invalid_tactic")
                        continue
                    if report is not None:
                        report._record(
                            custom_op,
                            input_shapes,
                            winner_identity,
                            status="hit",
                            source="bundled",
                            requested_policy=requested_policy,
                            runner=type(runners[r_id]).__name__,
                            tactic=file_tactic,
                        )
                    return True, r_id, file_tactic, None

        # 4. Fallback
        if report is not None:
            reasons = tuple(rejections or ("not_found",))
            report._record(
                custom_op,
                input_shapes,
                winner_identity,
                status="miss",
                source="fallback",
                requested_policy=requested_policy,
                runner=type(runners[0]).__name__ if runners else None,
                tactic=-1,
                reasons=reasons,
            )
            if self._v2_local.strict_replay:
                raise RuntimeError(
                    f"autotune strict replay miss for {custom_op}: "
                    f"input_shapes={input_shapes}, reasons={reasons}"
                )
        return False, 0, -1, None

    def _apply_tuning_overrides(self, tuning_config: TuningConfig) -> TuningConfig:
        """Return a ``TuningConfig`` with active context overrides applied.

        The result is cached so the same logical override produces the same
        object, keeping the nearest-profile LRU cache effective.
        """
        buckets = self._override_tuning_buckets
        round_up_flag = self._override_round_up
        profile_replays = self._override_cuda_graph_profile_replays

        per_config = self._override_config_cache.get(tuning_config)
        cache_key = (buckets, round_up_flag, profile_replays)
        if per_config is not None and cache_key in per_config:
            return per_config[cache_key]

        new_specs: list[DynamicTensorSpec] = []
        for spec in tuning_config.dynamic_tensor_specs:
            new_gen: tuple[int, ...] | Callable[[int], Iterable[int]]
            new_map: Callable[[int], int]
            if buckets is not None:
                new_gen = tuple(sorted(set(buckets)))
                new_map = make_bucket_mapper(new_gen, round_map=round_up_flag)
            elif round_up_flag:
                if isinstance(spec.gen_tuning_buckets, (list, tuple)):
                    sorted_gen = tuple(sorted(set(spec.gen_tuning_buckets)))
                    new_gen = sorted_gen
                    new_map = make_bucket_mapper(sorted_gen, round_map=True)
                else:
                    # gen_tuning_buckets is a callable — keep it, but build a
                    # mapper that rounds up to power-of-2 and clamps to the
                    # generated bucket set so we never exceed the last bucket.
                    gen_fn = spec.gen_tuning_buckets
                    new_gen = gen_fn

                    def _clamped_po2_mapper(x: int, gen_fn=gen_fn):
                        buckets = tuple(sorted(set(gen_fn(x))))
                        return make_bucket_mapper(buckets, round_map=True)(
                            next_positive_power_of_2(x)
                        )

                    new_map = _clamped_po2_mapper
            else:
                new_specs.append(spec)
                continue

            new_specs.append(
                DynamicTensorSpec(
                    input_idx=spec.input_idx,
                    dim_idx=spec.dim_idx,
                    gen_tuning_buckets=new_gen,
                    map_to_tuning_buckets=new_map,
                )
            )

        new_config = replace(
            tuning_config,
            dynamic_tensor_specs=tuple(new_specs),
            cuda_graph_profile_replays=(
                profile_replays
                if profile_replays is not None
                else tuning_config.cuda_graph_profile_replays
            ),
        )
        self._override_config_cache.setdefault(tuning_config, {})[cache_key] = (
            new_config
        )
        return new_config

    def protocol_context(
        self, custom_op: str, *, force_tune: bool = False
    ) -> TuningContext:
        """Current controls and cache identity for a protocol's prepared state."""
        return TuningContext(
            tuner=self,
            namespace=custom_op,
            tuning_enabled=force_tune
            or (self.is_tuning_mode and custom_op not in self._effective_skip_ops),
            force_tune=force_tune,
            scope=_tuning_scope.get(),
        )

    def choose_with_protocol(
        self,
        custom_op: str,
        protocol: TuningProtocol[T],
        *,
        force_tune: bool = False,
    ) -> T:
        """Run a custom tuning loop using this tuner's controls and storage.

        The protocol runs under the tuner's lock, including when tuning is
        disabled or the operation is skipped. It owns cache selection,
        preparation, measurement and result installation. Distributed protocols
        must coordinate their participants; this method performs no collectives.
        Calls sharing a tuner are serialized. Collective participants must not
        wait for another call blocked on that lock.

        ``force_tune`` requests a fresh search regardless of the ambient tuning
        mode or skip_ops policy. The protocol must honor it. The flag does not
        enable persistence or change the ambient tuning mode.

        Return the value from TuningResult and update tuning statistics.
        Records must be published explicitly through the context. They use the
        active v2 managed store or a separate memory partition, with keys owned
        by the protocol, and are not imported or exported by the v1 JSON API.
        """
        with self._lock:
            if self._v2_local.replay_report is not None and (
                force_tune or self.is_tuning_mode
            ):
                raise RuntimeError("replay diagnostics forbid protocol tuning")
            context = self.protocol_context(custom_op, force_tune=force_tune)
            result = protocol.run(context)
            report = self._v2_local.replay_report
            if report is not None:
                status = (
                    "skipped"
                    if context.skipped
                    else "hit"
                    if result.cache_hit
                    else "miss"
                )
                report._record(
                    custom_op,
                    (),
                    self._winner_cache_identity(),
                    status=status,
                    source="protocol",
                    runner=None,
                    tactic=None,
                    reasons=()
                    if result.cache_hit
                    else ("skip_ops" if context.skipped else "protocol_miss",),
                )
                if status == "miss" and self._v2_local.strict_replay:
                    raise RuntimeError(
                        f"autotune strict replay miss for protocol {custom_op}"
                    )
            if result.candidates:
                self.stats.tuned_op_total_configs[custom_op] = (
                    self.stats.tuned_op_total_configs.get(custom_op, 0)
                    + result.candidates
                )
                self.stats.tuned_op_successful_configs[custom_op] = (
                    self.stats.tuned_op_successful_configs.get(custom_op, 0)
                    + result.successful_candidates
                )
            if not result.cache_hit and not context.skipped:
                self.stats.cache_misses += 1
            return result.value

    def _batch_cache_hits(
        self, custom_op, runners, inputs, config, profiles, candidates
    ):
        """Collect speculative hits and their identities for group agreement."""
        if (
            len(profiles) < 2
            # Use the tuner's own bucket mapper, never speculate through a
            # caller's custom mapping function.
            or self._override_tuning_buckets is None
            or not self._winner_partitions.get(self._winner_cache_identity())
            or not all(r.can_batch_cache_lookups() for r in runners)
        ):
            return None
        identities = []
        hits: list[_MemoryHit] = []
        for profile in profiles:
            hit, runner_id, tactic, _ = self._search_cache_impl(
                custom_op,
                runners,
                profile.get_opt_shapes(),
                config,
                inputs,
                require_profiling_policy=True,
                profiling_candidates=candidates,
                validation_profile=profile,
                memory_only=True,
                memory_hits=hits,
            )
            if not hit:
                return None
            runner = runners[runner_id]
            try:
                identities.append(
                    _cache_hit_identity(
                        (runner_id, type(runner).__name__, tactic),
                        (runner, inputs),
                        "winner",
                    )
                )
            except Exception:
                return None
        return identities, runner_id, tactic, hits

    def choose_one(
        self,
        custom_op: str,
        runners: list[TunableRunner],
        tuning_config: TuningConfig,
        inputs: list[torch.Tensor],
        **kwargs,
    ) -> tuple[TunableRunner, Any]:
        """Choose the best runner and tactic combination through performance profiling.

        Args:
            custom_op (str): The name of the custom operation to be tuned
            runners (List[TunableRunner]): List of candidate implementations to profile
            tuning_config (TuningConfig): Configuration for the tuning process
            inputs (List[torch.Tensor]): Input tensors for profiling
            **kwargs: Arbitrary keyword arguments, will be passed to get_valid_tactics and forward method of each runner

        Returns:
            Tuple[TunableRunner, Any]: A tuple containing:
                - The selected runner implementation
                - The best tactic for that runner (-1 if using fallback)

        Note:
            The method profiles different implementations and tactics to find the
            optimal combination based on performance measurements. It caches results
            to avoid redundant profiling of the same configuration.
            Although runners[0] with tactic=-1 is always treated as the fallback runner.
            Runner authors are suggested to provide a fallback implementation for each runner to avoid potential issues.
        """
        # Hold the lock for the entire method.  In non-tuning mode this is a
        # fast cache lookup; in tuning mode it serializes GPU profiling which
        # must not run concurrently (measurements would interfere).
        # Note: this is a single global lock, so multi-threaded tuning on
        # separate GPUs is serialized.  Use multi-process (one per GPU) for
        # parallel multi-GPU tuning.
        # Skip profiling for ops in the skip_ops set — return fallback
        # immediately.  The fallback runner (runners[0], tactic=-1) uses
        # the op's built-in heuristic, avoiding kernel compilation.
        # Checked before acquiring the lock since _effective_skip_ops is
        # thread-local and does not touch shared state.
        if self.is_tuning_mode and _tune_process_group is not None:
            _check_tuning_group_phase(
                "operation",
                (
                    "choose_one",
                    custom_op,
                    [type(r).__name__ for r in runners],
                    custom_op in self._effective_skip_ops,
                    self._in_v2_context,
                ),
            )
        if custom_op in self._effective_skip_ops:
            logger.debug(
                f"[AutoTuner]: Skipping autotuning for '{custom_op}' "
                f"(in skip_ops). Using fallback tactic."
            )
            if not runners:
                raise ValueError(f"No runners provided for op '{custom_op}'")
            report = self._v2_local.replay_report
            if report is not None:
                with self._lock:
                    report._record(
                        custom_op,
                        self._get_input_sizes(inputs),
                        self._winner_cache_identity(),
                        status="skipped",
                        source="skip_ops",
                        runner=type(runners[0]).__name__,
                        tactic=-1,
                        reasons=("skip_ops",),
                    )
            return runners[0], -1

        with self._lock:
            # Apply tuning bucket / rounding overrides from autotune() context.
            if self._v2_local.replay_report is not None and self.is_tuning_mode:
                raise RuntimeError("replay diagnostics forbid tuning")
            if self._tuning_overrides_active:
                tuning_config = self._apply_tuning_overrides(tuning_config)
            # Apply the autotune_v2 measurement policy (how tactics are
            # timed during profiling); inert when no policy is active.
            # Design doc: docs/design_docs/autotuner_v2.md §2.5 -- the policy
            # is part of the store's environment identity, so entries tuned
            # under different policies never overwrite each other.
            measure_policy = self._effective_measure_policy
            if measure_policy is not None:
                tuning_config = self._apply_measure_policy(
                    tuning_config, measure_policy
                )

            input_shapes = tuple(self._get_input_sizes(inputs))

            # Early return if it's not tuning, use cache found one or fallback one
            if not self.is_tuning_mode:
                is_cache_hit, runner_id, tactic, _ = self.search_cache(
                    custom_op, runners, input_shapes, tuning_config, inputs=inputs
                )
                runner = runners[runner_id]
                # TODO: check the stored runner and tactic can implement this shape here
                # Should not directly try (runner, tactic) here, or it will hurt a lot of inference perf.

                # Record the cache miss config.
                # Expect no cache miss in inference. Thus, any cache miss should be recorded.
                if not is_cache_hit:
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "[AutoTuner]: Using fallback tactic for %s with input "
                            "shapes %s; generated key %s",
                            custom_op,
                            input_shapes,
                            AutoTuner._get_cache_key(
                                custom_op,
                                runners[0],
                                input_shapes,
                                tuning_config,
                                runners[0].get_cache_key_extras(inputs),
                            ),
                        )

                    # If the user has loaded an autotune cache (via
                    # ``autotune(cache=...)``) or warmed up profiling
                    # results *for this specific custom_op* in the
                    # current process but this particular input shape
                    # still falls back, that almost always means the
                    # runtime input is *outside the tuned range* (e.g.
                    # ``max_num_tokens`` was 2048 during tuning,
                    # runtime sees 4000).  This is a silent perf
                    # regression: the fallback tactic is correct but
                    # not optimised for this shape.  Warn once per
                    # unique (op, profile-signature) pair so the user
                    # can extend ``tuning_buckets`` / re-tune.
                    #
                    # The has-tune-data check is intentionally scoped
                    # to ``custom_op`` -- unrelated ops with their own
                    # cache entries should not trigger a "tuned range
                    # exceeded" warning for an op that was never tuned
                    # in the first place.  ``profiling_cache`` keys are
                    # ``ProfilingCacheKey`` instances and ``_file_configs``
                    # keys are ``str((custom_op, runner_class_name, profile))``,
                    # so we filter by ``custom_op`` on each.
                    # Both probes are O(cache size); `or` short-circuits, and the
                    # file scan is skipped entirely when no config file is loaded.
                    file_key_op_prefix = f"({repr(custom_op)}, "
                    has_tune_data = any(
                        k.custom_op == custom_op for k in self._winner_cache()
                    ) or (
                        not self._isolate_legacy_configs
                        and bool(self._file_configs)
                        and any(
                            k.startswith(file_key_op_prefix) for k in self._file_configs
                        )
                    )
                    if has_tune_data:
                        try:
                            signature = self._find_nearest_profile(
                                input_shapes, tuning_config
                            )
                        except Exception:
                            signature = tuple(tuple(s) for s in input_shapes)
                        warn_key = (custom_op, signature)
                        if warn_key not in self._logged_cache_miss_oor:
                            self._logged_cache_miss_oor.add(warn_key)
                            logger.warning(
                                f"[AutoTuner]: No tuned config covers "
                                f"{custom_op} input_shapes={input_shapes}; "
                                f"falling back to runner={runners[0].__class__.__name__} "
                                f"tactic=-1.  This shape is outside the tuning "
                                f"bucket range -- expand tuning_buckets / "
                                f"max_num_tokens during the next tuning "
                                f"pass to avoid this perf cliff."
                            )
                return runner, tactic

            assert len(runners) > 0, "At least one runner is required"
            assert all([isinstance(r, TunableRunner) for r in runners]), (
                "All Given runners must be subclass of TunableRunner"
            )

            # Default-candidate coverage (autotune_v2 contexts): the default
            # path (runners[0], tactic=-1) always races as a candidate, so a
            # tuned-and-persisted selection cannot lose to not tuning AT THE
            # PROBE inputs.  It is not a full regression guard: if the
            # synthetic probe misrepresents serving (routing distribution /
            # EP-sharded M, the #3622/#3537 class), the comparison itself is
            # off — representative probe construction is op-level work.
            # Scoped to v2 so plain autotune() selection is byte-identical.
            race_default = self._in_v2_context
            plan_error = None
            profiles = []
            profiling_candidates = None
            batch = None
            # Signatures read before enumeration; coverage keeps them even if
            # preparation changes a runner's pool (see get_tactic_cache_key).
            tactic_keys = None
            override_plan: tuple[Any, ...] | None = None
            try:
                profiles = self._generate_optimization_profiles(tuning_config, inputs)
                tactic_keys = _ProfilingCandidates.tactic_keys(runners, inputs)
                profiling_candidates = _ProfilingCandidates.from_runners(
                    runners, inputs, tactic_keys, race_default=race_default
                )
                if (
                    _tune_process_group is not None
                    and self._has_active_tactic_overrides()
                    and self._outer_tuning_op_name() is None
                ):
                    # Verify override agreement before cache checks so rank-local
                    # override mismatches fail cleanly without retiring a valid
                    # shared cache entry.
                    def override_blocked(rn: str, tac: Any) -> bool:
                        return self._blocklist.is_blocked(custom_op, rn, tac)

                    profile_overrides: list[Any] = []
                    for p_cand in (*profiles, None):
                        shapes = (
                            input_shapes if p_cand is None else p_cand.get_opt_shapes()
                        )
                        keys = [
                            (
                                r_id,
                                AutoTuner._get_cache_key(
                                    custom_op,
                                    r,
                                    shapes,
                                    tuning_config,
                                    r.get_cache_key_extras(inputs),
                                ),
                            )
                            for r_id, r in enumerate(runners)
                        ]
                        hit = self._lookup_tactic_override(
                            custom_op,
                            runners,
                            keys,
                            inputs,
                            blocked=override_blocked,
                            rejections=None,
                            validation_profile=p_cand,
                        )
                        profile_overrides.append(
                            (
                                hit[0],
                                hit[1],
                                runners[hit[0]].get_tactic_identity(inputs, hit[2]),
                            )
                            if hit is not None
                            else None
                        )
                    if any(item is not None for item in profile_overrides):
                        override_plan = tuple(profile_overrides)
                if _tune_process_group is not None and self._in_v2_context:
                    batch = self._batch_cache_hits(
                        custom_op,
                        runners,
                        inputs,
                        tuning_config,
                        profiles,
                        profiling_candidates,
                    )
            except (_TuningGroupError, _StickyCudaError):
                raise
            except Exception as exc:
                if _tune_process_group is None:
                    raise
                plan_error = f"{type(exc).__name__}: {exc}"
            # Use the existing plan reduction to avoid an extra collective
            # when any rank cannot reuse every profile from memory.
            batch_ready = _check_tuning_group_phase(
                ("profiles", custom_op),
                (len(profiles), self._profiling_policy(tuning_config), override_plan),
                plan_error,
                batch_ready=batch is not None,
            )
            # Record the total configs to try
            self.stats.tuned_op_total_configs[custom_op] = len(profiles)

            # Preparation can change a runner's hash, so keep parameters in runner order.
            runner_parameters = [
                inspect.signature(r.forward).parameters for r in runners
            ]

            incomplete_winner: tuple[int, Any] | None = None
            pbar = None
            runner_id = None
            tactic = None
            if batch_ready:
                assert batch is not None
                identities, last_runner, last_tactic, batch_hits = batch
                # Each persisted tactic was already checked. Encode its
                # identity only once, as it can itself be an iterator.
                _, agreed = _tuning_group_agreement(
                    ("cache_batch", custom_op), identities
                )
                if agreed:
                    # Agreement can outlive a probed winner. Only attach to
                    # the exact entry observed before the collective.
                    with self._lock:
                        for hit_identity, hit_key, hit_entry, hit_runner in batch_hits:
                            winners = (
                                self.profiling_cache
                                if hit_identity is None
                                else self._winner_partitions.get(hit_identity)
                            )
                            if (
                                winners is not None
                                and winners.get(hit_key) is hit_entry
                            ):
                                self._record_runner_alias(
                                    hit_identity,
                                    hit_key,
                                    hit_entry,
                                    hit_runner,
                                    provisional=self._is_provisional_winner(
                                        hit_identity, hit_key, hit_entry
                                    ),
                                )
                    # Keep the last measurement gate and runtime selection.
                    # A disagreement takes the original per-profile path.
                    runner_id, tactic = last_runner, last_tactic
                    profiles = []
            for _step, p in enumerate(profiles):
                tensors = None
                prepared_input_batches = None
                try:
                    # Check the cache before synthesizing profile inputs.
                    # `_prepare_input_tensors` launches a GPU kernel per
                    # `DynamicTensorSpec`; on a cache hit the synthesized
                    # tensors are immediately discarded.  Skipping them
                    # matters for callers that invoke `choose_one`
                    # repeatedly inside `autotune(True)` -- otherwise every
                    # warm-cache forward still fires those kernels, which
                    # CUPTI / nsys will attribute to the measured region
                    # and inflate per-forward timings (asymmetrically
                    # across runners, since their `dynamic_tensor_specs`
                    # differ -- enough to invert measured rankings).
                    #
                    # Passing `inputs=inputs` is safe: `_get_cache_key`
                    # uses `p.get_opt_shapes()` plus
                    # `get_cache_key_extras`, whose contract is to return
                    # dtype-like properties preserved by the synthesis
                    # initializers.  Matches the non-tuning branch above
                    # and the post-loop `search_cache` call below.
                    is_cache_hit, runner_id, tactic, _ = self.search_cache(
                        custom_op,
                        runners,
                        p.get_opt_shapes(),
                        tuning_config,
                        inputs=inputs,
                        require_profiling_policy=True,
                        profiling_candidates=profiling_candidates,
                        validation_profile=p,
                    )
                    # search_cache already resolved the tactic against the
                    # winner's profile and checked the local form against the
                    # blocklist. Resolving again with the runtime shape can
                    # select a different descriptor pool and lose the hit.
                    selection = (
                        (runner_id, type(runners[runner_id]).__name__, tactic)
                        if is_cache_hit
                        else None
                    )
                    discard_signals = None
                    if _tune_process_group is not None:
                        discard_signals = self._discard_change_signals(
                            custom_op,
                            runners,
                            p.get_opt_shapes(),
                            tuning_config,
                            inputs,
                        )
                    if not _all_ranks_hit_cache(
                        is_cache_hit,
                        selection,
                        identity_runner=(runners[runner_id], inputs)
                        if is_cache_hit
                        else None,
                        selection_kind="winner",
                        signals=discard_signals,
                    ):
                        discarded_consumers: dict = {}
                        if _tune_process_group is not None:
                            self._discard_profile_cache(
                                custom_op,
                                runners,
                                p.get_opt_shapes(),
                                tuning_config,
                                inputs,
                                group_changed_signals=discard_signals,
                                preserved_consumers=discarded_consumers,
                            )
                        input_preparation_oom = False
                        input_error = None
                        profile_discard_signals = None
                        try:
                            # Active capture is safe for skipped operations and warm cache hits, but
                            # input synthesis or profiling would mutate the caller's outer graph.
                            if torch.cuda.is_current_stream_capturing():
                                raise RuntimeError(
                                    "AutoTuner profiling cannot begin during an active outer CUDA Graph capture"
                                )
                            # Synthesize inputs only on the profiling path.
                            tensors = self._prepare_input_tensors(p, inputs)
                            # Apply the optional inputs_pre_hook to inject a
                            # deterministic / realistic distribution before
                            # the per-tactic profile loop.
                            if tuning_config.inputs_pre_hook is not None:
                                tensors = tuning_config.inputs_pre_hook(tensors)
                                # List subclasses may bind immutable per-call
                                # metadata needed for enumeration/cache writes.
                                if not isinstance(tensors, list):
                                    tensors = list(tensors)
                            prepared_input_batches = (
                                self._prepare_input_tensors_with_batches(
                                    tensors, tuning_config
                                )
                            )
                            if _tune_process_group is not None:
                                profile_discard_signals = self._discard_change_signals(
                                    custom_op,
                                    runners,
                                    p.get_opt_shapes(),
                                    tuning_config,
                                    inputs,
                                    profile_inputs=tensors,
                                )
                        except (torch.cuda.OutOfMemoryError, MemoryError):
                            input_preparation_oom = True
                            tensors = None
                            prepared_input_batches = None
                        except (_TuningGroupError, _StickyCudaError):
                            raise
                        except Exception as exc:
                            if _tune_process_group is None:
                                raise
                            input_error = f"{type(exc).__name__}: {exc}"
                            tensors = None
                            prepared_input_batches = None

                        if _sync_oom_across_tune_group(
                            input_preparation_oom,
                            phase=("inputs", custom_op, _step),
                            error=input_error,
                            signals=profile_discard_signals,
                        ):
                            tensors = None
                            prepared_input_batches = None
                            torch.cuda.empty_cache()
                            logger.warning(
                                "[Autotuner]: OOM detected, falling back to default tactic"
                            )
                            return runners[0], -1

                        assert tensors is not None
                        assert prepared_input_batches is not None
                        if _tune_process_group is not None:
                            self._discard_profile_cache(
                                custom_op,
                                runners,
                                p.get_opt_shapes(),
                                tuning_config,
                                inputs,
                                profile_inputs=tensors,
                                group_changed_signals=profile_discard_signals,
                                preserved_consumers=discarded_consumers,
                            )
                        if pbar is None:
                            # First profile to profile: let runners compile
                            # ahead for it and the remaining profiles.
                            for r in runners:
                                try:
                                    r.schedule_precompile(
                                        inputs,
                                        profiles[_step:],
                                        functools.partial(
                                            self._blocklist.filter, custom_op
                                        ),
                                    )
                                except Exception as exc:  # noqa: BLE001 -- a hint only
                                    logger.debug(
                                        "[Autotuner]: schedule_precompile failed for %s: %s",
                                        type(r).__name__,
                                        exc,
                                    )
                            pbar = tqdm.tqdm(
                                total=len(profiles),
                                initial=_step,
                                desc=f"[AutoTuner]: Tuning {custom_op}",
                                unit="profile",
                                leave=True,
                            )
                        min_time = float("inf")
                        # Fastest time profiled in this bucket so far. Factorized
                        # search profiles before choose_one sees any result, so
                        # min_time cannot serve as the early-stop reference.
                        profiled_best = float("inf")
                        # (time, runner_id, tactic) per candidate in enumeration
                        # order, for near-tie settling and the selection record.
                        measured: list[tuple[float, int, Any]] = []
                        # Initialize runner and tactic as None in case of no valid tactic or runners are found
                        runner_id, tactic = None, None
                        skipped_count = 0
                        comparison_complete = True
                        # Pass 1: enumerate and blocklist-filter all runners so
                        # the candidate budget divides only across runners that
                        # actually have valid tactics for this bucket (empty
                        # runners, e.g. low-M kernels at large M, do not steal
                        # candidate shares from active runners).
                        enumerated_runners: list[tuple[list[Any], bool]] = []
                        for r_id, r in enumerate(runners):
                            runner_preparation_oom = False
                            runner_error = None
                            valid_tactics = []
                            retry_tactics = False
                            try:
                                with self._active_tuning_op_scope(custom_op):
                                    valid_tactics = r.get_valid_tactics(tensors, p)
                                retry_tactics = (
                                    profiling_candidates is not None
                                    and r._retry_empty_tactics
                                    and not valid_tactics
                                )
                                valid_tactics = self._blocklist.filter(
                                    custom_op, r, valid_tactics
                                )
                            except (torch.cuda.OutOfMemoryError, MemoryError):
                                runner_preparation_oom = True
                                tensors = None
                                prepared_input_batches = None
                            except (_TuningGroupError, _StickyCudaError):
                                raise
                            except Exception as exc:
                                if _tune_process_group is None:
                                    raise
                                runner_error = f"{type(exc).__name__}: {exc}"
                                tensors = None
                                prepared_input_batches = None

                            if _sync_oom_across_tune_group(
                                runner_preparation_oom,
                                phase=("candidates", custom_op, _step, r_id),
                                selection=(valid_tactics, retry_tactics),
                                error=runner_error,
                                identity_runner=(r, tensors),
                                selection_kind="candidates",
                            ):
                                tensors = None
                                prepared_input_batches = None
                                torch.cuda.empty_cache()
                                logger.warning(
                                    "[Autotuner]: OOM detected, falling back to default tactic"
                                )
                                return runners[0], -1
                            enumerated_runners.append((valid_tactics, retry_tactics))

                        active_runners = sum(
                            1 for tacs, _ in enumerated_runners if tacs
                        )

                        for r_id, r in enumerate(runners):
                            valid_tactics, retry_tactics = enumerated_runners[r_id]
                            runner_preparation_oom = False
                            runner_error = None
                            raced_default = False
                            try:
                                valid_tactics = _apply_candidate_budget(
                                    r, tensors, p, valid_tactics, active_runners
                                )
                                if (
                                    r_id == 0
                                    and race_default
                                    and -1 not in valid_tactics
                                ):
                                    valid_tactics = [-1, *valid_tactics]
                                    raced_default = True
                            except (torch.cuda.OutOfMemoryError, MemoryError):
                                runner_preparation_oom = True
                                tensors = None
                                prepared_input_batches = None
                            except (_TuningGroupError, _StickyCudaError):
                                raise
                            except Exception as exc:
                                if _tune_process_group is None:
                                    raise
                                runner_error = f"{type(exc).__name__}: {exc}"
                                tensors = None
                                prepared_input_batches = None

                            if _sync_oom_across_tune_group(
                                runner_preparation_oom,
                                phase=("budget", custom_op, _step, r_id),
                                selection=(valid_tactics, retry_tactics),
                                error=runner_error,
                                identity_runner=(r, tensors),
                                selection_kind="candidates",
                            ):
                                tensors = None
                                prepared_input_batches = None
                                torch.cuda.empty_cache()
                                logger.warning(
                                    "[Autotuner]: OOM detected, falling back to default tactic"
                                )
                                return runners[0], -1

                            try:
                                if (
                                    "do_preparation" in runner_parameters[r_id]
                                    and valid_tactics
                                ):
                                    handled = r.precompile_tactics(
                                        tensors, valid_tactics, p, **kwargs
                                    )
                                    if not handled:
                                        r(
                                            tensors,
                                            tactic=-1,
                                            do_preparation=True,
                                            **kwargs,
                                        )
                            except (torch.cuda.OutOfMemoryError, MemoryError):
                                runner_preparation_oom = True
                                tensors = None
                                prepared_input_batches = None
                            except (_TuningGroupError, _StickyCudaError):
                                raise
                            except Exception as exc:
                                if _tune_process_group is None:
                                    raise
                                runner_error = f"{type(exc).__name__}: {exc}"
                                tensors = None
                                prepared_input_batches = None

                            if _sync_oom_across_tune_group(
                                runner_preparation_oom,
                                phase=("runner_prepared", custom_op, _step, r_id),
                                error=runner_error,
                            ):
                                tensors = None
                                prepared_input_batches = None
                                torch.cuda.empty_cache()
                                logger.warning(
                                    "[Autotuner]: OOM detected, falling back to default tactic"
                                )
                                return runners[0], -1

                            runner_compared = not valid_tactics

                            def profile(tac):
                                nonlocal skipped_count, profiled_best
                                early_stop = {}
                                # A rank-local stop against an all-reduced
                                # threshold could let a candidate win without
                                # full sampling, so tuning groups sample fully.
                                if (
                                    tuning_config.early_stop_ratio is not None
                                    and _tune_process_group is None
                                    and profiled_best < float("inf")
                                ):
                                    early_stop["stop_above"] = (
                                        profiled_best * tuning_config.early_stop_ratio
                                    )
                                try:
                                    time_measured = self._profile_single_kernel(
                                        r,
                                        tensors,
                                        tac,
                                        tuning_config,
                                        input_tensor_batches=prepared_input_batches,
                                        **early_stop,
                                        **kwargs,
                                    )
                                    profiled_best = min(profiled_best, time_measured)
                                except (torch.cuda.OutOfMemoryError, MemoryError):
                                    # Distributed autotuning: the per-tactic
                                    # all-reduce must run the same number of
                                    # times on every rank. Bubbling OOM up to
                                    # choose_one's outer handler early-returns
                                    # runners[0], -1 on this rank while peers
                                    # keep profiling -- the next tactic's
                                    # all_reduce then deadlocks. When a tune
                                    # group is set, treat OOM like any other
                                    # failed tactic (free memory, disqualify
                                    # with inf, keep looping in lockstep) so
                                    # cardinality is preserved. Without a group
                                    # the original early-return path is kept.
                                    if _tune_process_group is None:
                                        raise
                                    with contextlib.suppress(Exception):
                                        torch.cuda.empty_cache()
                                    skipped_count += 1
                                    time_measured = float("inf")
                                except Exception as e:
                                    skipped_count += 1
                                    shapes = self._get_input_sizes(tensors)
                                    logger.debug(
                                        f"[Autotuner]: Skipping tactic {r} {tac}, due to failure while profiling: {e}"
                                    )
                                    logger.debug(
                                        f"[Autotuner]: Failed when profiling {r} {tac}, shapes={shapes}. Error occurred: {e}"
                                    )

                                    # Record the failed tactic value for the
                                    # blocklist generator.
                                    self.stats.failed_tactics.setdefault(
                                        f"{custom_op}::{r.__class__.__name__}", set()
                                    ).add(_tactic_to_json_hashable(tac))

                                    # Record the failed profiling combinations
                                    if (
                                        custom_op
                                        not in self.stats.failed_profiling_count
                                    ):
                                        self.stats.failed_profiling_count[custom_op] = (
                                            set()
                                        )
                                    self.stats.failed_profiling_count[custom_op].add(
                                        AutoTuner._get_cache_key(
                                            custom_op,
                                            r,
                                            p.get_opt_shapes(),
                                            tuning_config,
                                            r.get_cache_key_extras(tensors),
                                        )
                                    )
                                    self._stop_on_lost_cuda_context(
                                        e, custom_op, r, tac, tensors
                                    )

                                    # Set time_measured to inf to notify the failure of the tactic. This can happen when `get_valid_tactics` mistakenly return wrong tactics
                                    # or some runtime error occurs during profiling.
                                    time_measured = float("inf")
                                return time_measured

                            # The capability check is rank-invariant, so non-MoE
                            # runners skip the admission all-gather on every rank.
                            if (
                                self._effective_moe_search_strategy == "factorized"
                                and callable(
                                    getattr(r, "get_factorized_tactic_space", None)
                                )
                            ):
                                from flashinfer.autotuner.moe_search import (
                                    iter_moe_tactic_results,
                                )

                                # v2's raced default is not a factorized tactic:
                                # profile it on its own, then search the rest.
                                tactic_results = iter_moe_tactic_results(
                                    r,
                                    tensors,
                                    valid_tactics[1:]
                                    if raced_default
                                    else valid_tactics,
                                    profile,
                                    normalize=_tactic_to_json_hashable,
                                    process_group=_tune_process_group,
                                )
                                if raced_default:
                                    tactic_results = itertools.chain(
                                        [(-1, profile(-1))], tactic_results
                                    )
                            else:
                                tactic_results = (
                                    (tac, profile(tac)) for tac in valid_tactics
                                )
                            for tac, time_measured in tactic_results:
                                measured.append((time_measured, r_id, tac))
                                runner_compared |= time_measured < float("inf")
                                if time_measured < min_time:
                                    min_time = time_measured
                                    runner_id, tactic = r_id, tac
                            comparison_complete &= runner_compared and not retry_tactics

                        if skipped_count > 0:
                            logger.info(
                                f"[Autotuner]: Skipped {skipped_count} unsupported tactic(s) for {custom_op} "
                                f"(enable debug logs to see details)"
                            )

                        if runner_id is not None:
                            # At least one valid (runner, tactic) pair is found
                            winner = self._settle_near_ties(
                                measured,
                                functools.partial(
                                    self._retime_candidate,
                                    runners,
                                    tensors,
                                    tuning_config,
                                    prepared_input_batches,
                                    kwargs,
                                ),
                                self._tie_tolerance,
                            )
                            _, runner_id, tactic = measured[winner]
                            # Publish and look up coverage using the prepared runners'
                            # hashes, but the pool signatures read before enumeration.
                            profiling_candidates = _ProfilingCandidates.from_runners(
                                runners, inputs, tactic_keys, race_default=race_default
                            )
                            cache_key = self._get_cache_key(
                                custom_op,
                                runners[runner_id],
                                p.get_opt_shapes(),
                                tuning_config,
                                runners[runner_id].get_cache_key_extras(tensors),
                            )
                            if (
                                profiling_candidates is not None
                                and not comparison_complete
                            ):
                                # Leave the comparison eligible for a later retry.
                                runner = runners[runner_id]
                                if cache_key == self._get_cache_key(
                                    custom_op,
                                    runner,
                                    input_shapes,
                                    tuning_config,
                                    runner.get_cache_key_extras(inputs),
                                ):
                                    incomplete_winner = (runner_id, tactic)
                                pbar.update(1)
                                continue
                            if _tune_process_group is None:
                                self._discard_profile_cache(
                                    custom_op,
                                    runners,
                                    p.get_opt_shapes(),
                                    tuning_config,
                                    inputs,
                                    profile_inputs=tensors,
                                    republish_key=cache_key.file_key,
                                    preserved_consumers=discarded_consumers,
                                )
                            self._cache_profile_result(
                                cache_key,
                                p,
                                tuning_config,
                                tactic,
                                self._selection_record(
                                    [t for t, _, _ in measured], winner
                                ),
                                profiling_candidates=profiling_candidates,
                                runner=runners[runner_id],
                                preserved_consumers=discarded_consumers,
                            )
                            self.stats.tuned_op_successful_configs[custom_op] = (
                                self.stats.tuned_op_successful_configs.get(custom_op, 0)
                                + 1
                            )
                            logger.debug(
                                f"[Autotuner]: profiling chosen runner: {runners[runner_id]} {tactic} for {cache_key}"
                            )

                except (torch.cuda.OutOfMemoryError, MemoryError):
                    torch.cuda.empty_cache()
                    logger.warning(
                        "[Autotuner]: OOM detected, falling back to default tactic"
                    )
                    return runners[0], -1

                if pbar is not None:
                    pbar.update(1)

            if (
                _tune_process_group is not None
                and runner_id is not None
                and tactic is not None
            ):
                _check_tuning_group_phase(
                    ("measured_selection", custom_op),
                    tactic,
                    identity_runner=(runners[runner_id], inputs),
                    selection_kind="tactic",
                )

            if pbar is not None:
                pbar.close()

            # Get the best runner and tactic from cache
            # If no valid tactic is found, the fallback runner and tactic will be used
            has_selection, runner_id, tactic, _ = self.search_cache(
                custom_op,
                runners,
                input_shapes,
                tuning_config,
                inputs=inputs,
                require_profiling_policy=True,
                profiling_candidates=profiling_candidates,
            )

            if not has_selection and incomplete_winner is not None:
                measured_runner_id, measured_tactic = incomplete_winner
                if self._tactic_still_valid(
                    runners[measured_runner_id],
                    inputs,
                    measured_tactic,
                    custom_op,
                    "profiling",
                ):
                    has_selection = True
                    runner_id, tactic = incomplete_winner
            if _tune_process_group is not None:
                # Rank-local inputs can reject a winner after profile agreement.
                selection = (runner_id, type(runners[runner_id]).__name__, tactic)
                final_discard_signals = self._discard_change_signals(
                    custom_op,
                    runners,
                    input_shapes,
                    tuning_config,
                    inputs,
                    record_group_rejection=True,
                )
                if not _all_ranks_hit_cache(
                    has_selection,
                    selection,
                    phase=("final_selection", custom_op),
                    identity_runner=(runners[runner_id], inputs),
                    selection_kind="winner",
                    signals=final_discard_signals,
                ):
                    # Serving does not consult the tuning group.
                    self._discard_profile_cache(
                        custom_op,
                        runners,
                        input_shapes,
                        tuning_config,
                        inputs,
                        record_group_rejection=True,
                        group_changed_signals=final_discard_signals,
                    )
                    return runners[0], -1
            return runners[runner_id], tactic

    def _clear_rejected_profile(self, identity, key: ProfilingCacheKey) -> None:
        # Selection alone cannot revive a retired record. Only the exact
        # published key (or a legacy winner eligible for save) can replace it.
        if self._v2_local.provisional is not None or not self.disk_cache_enabled:
            return
        rejected = self._rejected_bucket(identity, key.collective_ranks)
        if rejected:
            rejected.discard(key.file_key)
        if identity is None:
            self._invalidated_file_keys.discard(key.file_key)

    def _keep_listed_record(self, custom_op: str):
        """Managed-record predicate for this process's tactics blocklist.

        None when no blocklist is loaded, so retirement removes every record.
        """
        if not self._blocklist.is_loaded:
            return None
        blocklist = self._blocklist
        return lambda record: blocklist.is_blocked(
            custom_op, record.runner, record.tactic
        )

    def _discard_keys(
        self,
        custom_op,
        runners,
        input_shapes,
        tuning_config,
        inputs,
        profile_inputs=None,
        *,
        include_legacy: bool = False,
    ) -> set[ProfilingCacheKey]:
        # The change vote and discard must cover the same keys. Only managed
        # rejections retire legacy aliases shared by other configurations.
        keys = set()
        for runner in runners:
            legacy = (
                getattr(runner, "legacy_cache_key_extras", None)
                if include_legacy
                else None
            )
            # Older runners may include exact dimensions in their extras.
            for tensors in (inputs, profile_inputs):
                if tensors is None:
                    continue
                key = self._get_cache_key(
                    custom_op,
                    runner,
                    input_shapes,
                    tuning_config,
                    runner.get_cache_key_extras(tensors),
                )
                keys.add(key)
                if legacy is not None:
                    keys.update(
                        replace(key, extras=extras) for extras in legacy(tensors)
                    )
        return keys

    def _discard_change_signals(
        self,
        custom_op,
        runners,
        input_shapes,
        tuning_config,
        inputs,
        *,
        profile_inputs=None,
        republish_key: str | None = None,
        record_group_rejection: bool = False,
    ) -> list[int]:
        """Predict served-state changes under the lock held through the gate and discard.

        A tuning miss can still retire a replayable winner with another policy.
        Read existing partitions only, since an agreed hit skips the discard.
        """
        identity = self._winner_cache_identity()
        winners: dict = (
            self.profiling_cache
            if identity is None
            else (self._winner_partitions.get(identity) or {})
        )
        store = self._active_managed_store
        provisional = self._v2_local.provisional is not None
        changed: set[tuple[int, ...] | None] = set()
        rejected_file_keys: set[tuple] = set()
        for key in self._discard_keys(
            custom_op,
            runners,
            input_shapes,
            tuning_config,
            inputs,
            profile_inputs,
            include_legacy=record_group_rejection and store is not None,
        ):
            ranks, file_key = key.collective_ranks, key.file_key
            if key in winners:
                changed.add(ranks)
            if identity is not None:
                if file_key not in (self._excluded_bucket(identity, ranks) or ()):
                    changed.add(ranks)
            elif not provisional:
                entries = (
                    self._file_configs
                    if ranks is None
                    else self._group_file_configs.get(ranks, {})
                )
                if file_key in entries or (
                    ranks is None and file_key not in self._invalidated_file_keys
                ):
                    changed.add(ranks)
            if store is not None and not provisional:
                memo = (str(store.root), store.env_hash, key.key_fields)
                if ranks is None:
                    if memo in self._managed_decoded or (
                        file_key != republish_key
                        and (
                            file_key in store._hits
                            or file_key in store._unpreloaded_hits
                        )
                    ):
                        changed.add(ranks)
                elif (
                    file_key != republish_key
                    and file_key not in (self._rejected_bucket(identity, ranks) or ())
                    and (
                        memo in self._managed_decoded
                        or file_key in store._hits
                        or file_key in store._unpreloaded_hits
                    )
                ):
                    changed.add(ranks)
            if record_group_rejection:
                if file_key not in (self._rejected_bucket(identity, ranks) or ()):
                    changed.add(ranks)
                elif ranks not in changed:
                    # A previous rejection may still retire a new runner alias.
                    rejected_file_keys.add((ranks, file_key))
        if rejected_file_keys:
            for alias in winners:
                if (alias.collective_ranks, alias.file_key) in rejected_file_keys:
                    changed.add(alias.collective_ranks)
        return [int(None in changed), int(any(r is not None for r in changed))]

    def _discard_profile_cache(
        self,
        custom_op,
        runners,
        input_shapes,
        tuning_config,
        inputs,
        *,
        profile_inputs=None,
        republish_key: str | None = None,
        record_group_rejection: bool = False,
        group_changed_signals: Sequence[int] | None = None,
        preserved_consumers: dict | None = None,
    ) -> None:
        """Retire old winners and shortlists within the active identity.

        Distributed rejection runs before profiling so failure cannot revive
        divergent winners. Single-process retuning commits only on success.
        Collective discards retire managed keys in _group_rejected_file_keys
        without changing the shared store or _managed_decoded.
        A managed record whose tactic this process's tactics blocklist lists
        stays on disk: no lookup here serves it, and the store is shared with
        processes that may run without the blocklist. The store decides on
        the record on disk, not on this process's lookup memos, since another
        process may have published since. A successful retune overwrites it
        through publish.
        """
        winners = self._winner_cache()
        ranked = self._ranked_cache()
        identity = self._winner_cache_identity()
        store = self._active_managed_store
        keep = self._keep_listed_record(custom_op) if store is not None else None
        rejected_file_keys: set[tuple] = set()
        changed: set[tuple[int, ...] | None] = set()

        def exclude(bucket: set[str], key: ProfilingCacheKey) -> None:
            file_key = key.file_key
            if file_key not in bucket:
                bucket.add(file_key)
                changed.add(key.collective_ranks)

        keys = self._discard_keys(
            custom_op,
            runners,
            input_shapes,
            tuning_config,
            inputs,
            profile_inputs,
            include_legacy=record_group_rejection and store is not None,
        )
        all_scopes = {key.collective_ranks for key in keys}
        for key in keys:
            ranks = key.collective_ranks
            old_winner = winners.get(key)
            if old_winner is not None and preserved_consumers is not None:
                self._snapshot_key_consumers(
                    identity, winners, key, old_winner, preserved_consumers
                )
            if winners.pop(key, None) is not None:
                changed.add(ranks)
            ranked.pop(key, None)
            self._forget_winner_metadata(identity, key)
            if identity is not None:
                exclude(self._excluded_bucket(identity, ranks, create=True), key)
            elif self._v2_local.provisional is None:
                # A short run replaces only the memory winner.
                entries = (
                    self._file_configs
                    if ranks is None
                    else self._group_file_configs.get(ranks, {})
                )
                if entries.pop(key.file_key, None) is not None:
                    changed.add(ranks)
                if ranks is None:
                    self._file_config_policies.pop(key.file_key, None)
                    self._file_config_selections.pop(key.file_key, None)
                    exclude(self._invalidated_file_keys, key)
            if record_group_rejection:
                exclude(self._rejected_bucket(identity, ranks, create=True), key)
                rejected_file_keys.add((ranks, key.file_key))
            if store is not None and self._v2_local.provisional is None:
                memo = (str(store.root), store.env_hash, key.key_fields)
                if ranks is None:
                    if self._managed_decoded.pop(memo, None) is not None:
                        changed.add(ranks)
                    # Keep a successful same-key replacement visible to other
                    # readers until publish atomically overwrites the file.
                    if key.file_key != republish_key:
                        if (
                            key.file_key in store._hits
                            or key.file_key in store._unpreloaded_hits
                        ):
                            changed.add(ranks)
                        store.discard(key.file_key, keep=keep)
                elif key.file_key != republish_key:
                    # A peer may have the record even when this rank missed.
                    has_record = (
                        memo in self._managed_decoded
                        or key.file_key in store._hits
                        or key.file_key in store._unpreloaded_hits
                    )
                    if has_record or (
                        group_changed_signals is not None and group_changed_signals[1]
                    ):
                        exclude(
                            self._rejected_bucket(identity, ranks, create=True), key
                        )
        if rejected_file_keys:
            # Retire other runner_hash instances of the same file_key in this identity.
            for table in (winners, ranked):
                for alias_key in [
                    k
                    for k in table
                    if (k.collective_ranks, k.file_key) in rejected_file_keys
                ]:
                    table.pop(alias_key, None)
                    if table is winners:
                        changed.add(alias_key.collective_ranks)
                    self._forget_winner_metadata(identity, alias_key)
        # Reprofiling may fail without ever publishing a replacement. All
        # participants must invalidate together even on a local cache miss.
        if group_changed_signals is not None:
            invalidated_scopes: set[tuple[int, ...] | None] = set()
            if group_changed_signals[0]:
                invalidated_scopes.add(None)
            if group_changed_signals[1]:
                invalidated_scopes.update(r for r in all_scopes if r is not None)
        else:
            invalidated_scopes = changed
        for ranks in invalidated_scopes:
            self._invalidate_served_configs(ranks, custom_op)
        if identity is None and self._v2_local.provisional is None:
            self._dirty = True
            self._dirty_seq += 1

    @staticmethod
    def _selection_record(times: list[float], winner: int) -> dict[str, Any]:
        """How the tactic at ``times[winner]`` was chosen, saved with its entry.

        ``runner_up_ms`` is the fastest other candidate's time and ``margin``
        is ``runner_up_ms / time_ms - 1``, both from the first measurement.
        When ``tie_tolerance`` kept an earlier-enumerated tactic over a faster
        one, ``runner_up_ms`` is below ``time_ms`` and ``margin`` is negative.
        """
        others = [t for i, t in enumerate(times) if i != winner and t < float("inf")]
        time_ms = times[winner]
        runner_up_ms = min(others, default=None)
        return {
            "time_ms": round(time_ms, 6),
            "runner_up_ms": None if runner_up_ms is None else round(runner_up_ms, 6),
            "margin": (
                round(runner_up_ms / time_ms - 1.0, 6)
                if runner_up_ms is not None and time_ms > 0
                else None
            ),
            "candidates": len(others) + 1,
        }

    def _settle_near_ties(
        self,
        measured: list[tuple[float, int, Any]],
        retime: Callable[[int, Any], float],
        tolerance: float,
    ) -> int:
        """Return the index in ``measured`` of the tactic to keep (#7884).

        ``measured`` holds ``(time_ms, runner_id, tactic)`` per candidate in
        enumeration order. The candidates within ``tolerance`` of the fastest
        and enumerated before it (at most ``_TIE_MAX_CONTENDERS``) are re-timed
        against it in that order, alternating over ``_TIE_CONFIRM_ROUNDS``
        rounds; the first whose mean stays within ``tolerance`` is kept, else
        the fastest. Unlike measured order, enumeration order is the same in
        every process, and all ranks see the same group-reduced times.
        """
        inf = float("inf")
        finite = [i for i, (t, _, _) in enumerate(measured) if t < inf]
        # min() keeps the first of equal times, as the strict argmin does.
        fastest = min(finite, key=lambda i: measured[i][0])
        limit = measured[fastest][0] * (1.0 + tolerance)
        contenders = [i for i in finite if i < fastest and measured[i][0] <= limit]
        for i in contenders[: self._TIE_MAX_CONTENDERS]:
            own: list[float] = []
            ref: list[float] = []
            for round_idx in range(self._TIE_CONFIRM_ROUNDS):
                pair = ((i, own), (fastest, ref))
                # Alternate the order so drift favours neither of the two.
                for j, out in pair if round_idx % 2 == 0 else pair[::-1]:
                    _, runner_id, tactic = measured[j]
                    out.append(retime(runner_id, tactic))
            # A failed re-timing is inf, so that contender is not kept.
            if max(own + ref) < inf and statistics.fmean(own) <= statistics.fmean(
                ref
            ) * (1.0 + tolerance):
                return i
        return fastest

    def _retime_candidate(
        self,
        runners: list[TunableRunner],
        inputs: list[Any],
        tuning_config: TuningConfig,
        input_tensor_batches: list[list[Any]] | None,
        kwargs: dict[str, Any],
        runner_id: int,
        tactic: Any,
    ) -> float:
        """Re-time a near-tied candidate; any failure, OOM included, is inf."""
        try:
            return self._profile_single_kernel(
                runners[runner_id],
                inputs,
                tactic,
                tuning_config,
                input_tensor_batches=input_tensor_batches,
                **kwargs,
            )
        except Exception as e:
            logger.debug(
                f"[Autotuner]: Not keeping tactic {runners[runner_id]} {tactic}, "
                f"which failed while being re-timed: {e}"
            )
            with contextlib.suppress(Exception):
                torch.cuda.synchronize()
            with contextlib.suppress(Exception):
                torch.cuda.cudart().cudaGetLastError()
            return float("inf")

    def _is_provisional_winner(
        self, identity: tuple | None, key: ProfilingCacheKey, winner: tuple
    ) -> bool:
        if not self._provisional_winners and not self._partition_provisional_winners:
            return False
        if identity is None:
            return self._provisional_winners.get(key) is winner
        return self._partition_provisional_winners.get((identity, key)) is winner

    def _forget_winner_metadata(
        self, identity: tuple | None, key: ProfilingCacheKey
    ) -> None:
        self._alias_key_consumers.pop((identity, key), None)
        self._profiling_cache_policies.pop((identity, key), None)
        self._profiling_cache_selections.pop((identity, key), None)
        self._profiling_cache_candidates.pop((identity, key), None)
        if identity is None:
            self._provisional_winners.pop(key, None)
        else:
            self._partition_provisional_winners.pop((identity, key), None)

    def _remove_alias_consumer(
        self, identity: tuple | None, key: ProfilingCacheKey, runner_id: int
    ) -> None:
        consumer_key = (identity, key)
        consumers = self._alias_key_consumers.get(consumer_key)
        if consumers is not None:
            consumers.discard(runner_id)
            if (
                not consumers
                and self._alias_key_consumers.get(consumer_key) is consumers
            ):
                del self._alias_key_consumers[consumer_key]

    def _unlink_runner_alias_entry(
        self, runner_id: int, entry: _RunnerAliasEntry
    ) -> None:
        for aliases in entry[1:]:
            for (identity, _, _), (key, _) in aliases.items():
                self._remove_alias_consumer(identity, key, runner_id)

    def _invalidate_detached_entries(
        self, pending: list[tuple[int, _RunnerAliasEntry]]
    ) -> None:
        # A runner can still hold a provisional alias after a peer remeasures
        # its replacement durably and empties the provisional winner maps.
        # A scan can discover other dead runners sharing this winner. Check
        # their remaining slots too, without recursing through a GC cycle.
        while pending:
            _, entry = pending.pop()
            _, durable_keys, provisional_keys = entry
            for slot, (key, winner) in durable_keys.items():
                identity = slot[0]
                winners = (
                    self.profiling_cache
                    if identity is None
                    else self._winner_partitions.get(identity)
                )
                if winners is None or winners.get(key) is not winner:
                    continue
                provisional = provisional_keys.get(slot)
                had_replacement = (
                    provisional is not None
                    and provisional[0] != key
                    and provisional[0] in winners
                )
                # Without a replacement or another tracked owner, no one
                # can hide this winner. Leave serving-only hits unpromoted.
                if (
                    not had_replacement
                    and (identity, key) not in self._alias_key_consumers
                ):
                    continue
                superseded, has_consumer = self._alias_superseded_status(
                    identity, key, winner, dead_entries=pending
                )
                # Losing the last unmutated consumer hides the durable alias.
                # Losing the last mutated consumer makes it reusable again.
                if (not had_replacement and superseded) or (
                    had_replacement and not has_consumer
                ):
                    self._invalidate_served_configs(key.collective_ranks, key.custom_op)

    def _detach_runner_alias_entry(
        self, runner_id: int, entry: _RunnerAliasEntry
    ) -> None:
        self._unlink_runner_alias_entry(runner_id, entry)
        self._invalidate_detached_entries([(runner_id, entry)])

    def _detach_runner_consumer(
        self,
        identity: tuple | None,
        old_key: ProfilingCacheKey,
        runner_id: int,
        durable_keys: _RunnerAliasKeys,
        provisional_keys: _RunnerAliasKeys,
        slot: tuple[tuple | None, tuple[int, ...] | None, tuple],
    ) -> None:
        # A provisional overwrite can share its key with the durable alias.
        for aliases in (durable_keys, provisional_keys):
            current = aliases.get(slot)
            if current is not None and current[0] == old_key:
                return
        self._remove_alias_consumer(identity, old_key, runner_id)

    def _drain_stale_runner_alias_refs(self) -> None:
        pending = self._stale_runner_alias_refs
        if self._draining_stale_runner_alias_refs or not pending:
            return
        self._draining_stale_runner_alias_refs = True
        try:
            while pending:
                # Keep work visible to token readers until the epoch is updated.
                index = len(pending) - 1
                item = pending[index]
                runner_id, dead_ref = item
                entry = self._runner_alias_keys.get(runner_id)
                if entry is not None and entry[0] is dead_ref:
                    # Preserve ownership for retry if invalidation raises.
                    self._detach_runner_alias_entry(runner_id, entry)
                    if self._runner_alias_keys.get(runner_id) is entry:
                        del self._runner_alias_keys[runner_id]
                # A callback can append, and a reentrant clear can empty the list.
                if index < len(pending) and pending[index] == item:
                    del pending[index]
                else:
                    with contextlib.suppress(ValueError):
                        pending.remove(item)
        finally:
            self._draining_stale_runner_alias_refs = False

    @staticmethod
    def _runner_matches_key(runner: TunableRunner, key: ProfilingCacheKey) -> bool:
        try:
            return (
                runner.__class__.__name__ == key.runner_class_name
                and getattr(runner, "collective_ranks", None) == key.collective_ranks
                and hash(runner) == key.runner_hash
            )
        except Exception:
            return False

    def _has_live_alias_consumer(
        self, identity: tuple | None, key: ProfilingCacheKey, expected_winner: tuple
    ) -> bool:
        self._drain_stale_runner_alias_refs()
        self._promote_key_hit_consumers(identity, key)
        consumer_key = (identity, key)
        consumers = self._alias_key_consumers.get(consumer_key)
        if not consumers:
            return False
        winners = (
            self.profiling_cache
            if identity is None
            else self._winner_partitions.get(identity)
        )
        slot = (identity, key.collective_ranks, key.key_fields)
        dead_entries: list[tuple[int, _RunnerAliasEntry]] = []
        has_live = False
        # A reload may replace a winner without changing its key. A weakref
        # callback can also remove a consumer reentrantly under the RLock.
        for runner_id in tuple(consumers):
            entry = self._runner_alias_keys.get(runner_id)
            runner = entry[0]() if entry is not None else None
            if entry is not None and runner is None:
                del self._runner_alias_keys[runner_id]
                self._unlink_runner_alias_entry(runner_id, entry)
                dead_entries.append((runner_id, entry))
            elif entry is not None and runner is not None:
                _, durable_keys, provisional_keys = entry
                durable = durable_keys.get(slot)
                provisional = provisional_keys.get(slot)
                holds_durable = (
                    durable is not None
                    and durable[0] == key
                    and durable[1] is expected_winner
                )
                holds_provisional = (
                    provisional is not None
                    and provisional[0] == key
                    and provisional[1] is expected_winner
                )
                if holds_durable or holds_provisional:
                    # A provisional switch still needs its durable fallback.
                    if (
                        holds_durable
                        and not holds_provisional
                        and provisional is not None
                        and provisional[0] != key
                        and winners is not None
                        and provisional[0] in winners
                    ) or self._runner_matches_key(runner, key):
                        has_live = True
                        break
                    # Keep ownership in case the runner mutates back.
                    continue
            consumers.discard(runner_id)
        if not consumers and self._alias_key_consumers.get(consumer_key) is consumers:
            del self._alias_key_consumers[consumer_key]
        if dead_entries:
            self._invalidate_detached_entries(dead_entries)
        return has_live

    def _is_provisionally_superseded(
        self,
        identity: tuple | None,
        key: ProfilingCacheKey,
        winner: tuple,
    ) -> bool:
        """Whether every live consumer of this durable alias has an active provisional replacement."""
        self._drain_stale_runner_alias_refs()
        return self._alias_superseded_status(identity, key, winner)[0]

    def _alias_superseded_status(
        self,
        identity: tuple | None,
        key: ProfilingCacheKey,
        winner: tuple,
        *,
        dead_entries: list[tuple[int, _RunnerAliasEntry]] | None = None,
        assume_runner_key: tuple[int, ProfilingCacheKey | None] | None = None,
    ) -> tuple[bool, bool]:
        """Return (superseded, has_live_consumer) without draining GC callbacks."""
        self._promote_key_hit_consumers(identity, key)
        consumer_key = (identity, key)
        consumers = self._alias_key_consumers.get(consumer_key)
        if not consumers:
            return False, False
        winners = (
            self.profiling_cache
            if identity is None
            else self._winner_partitions.get(identity)
        )
        if winners is None or winners.get(key) is not winner:
            return False, False
        slot = (identity, key.collective_ranks, key.key_fields)
        pending = dead_entries if dead_entries is not None else []
        has_live = superseded = False
        for runner_id in tuple(consumers):
            entry = self._runner_alias_keys.get(runner_id)
            if entry is None:
                consumers.discard(runner_id)
                continue
            runner = entry[0]()
            if runner is None:
                del self._runner_alias_keys[runner_id]
                self._unlink_runner_alias_entry(runner_id, entry)
                consumers.discard(runner_id)
                pending.append((runner_id, entry))
                continue
            _, durable_keys, provisional_keys = entry
            durable = durable_keys.get(slot)
            provisional = provisional_keys.get(slot)
            holds_provisional = (
                provisional is not None
                and provisional[0] == key
                and provisional[1] is winner
            )
            holds_durable = (
                durable is not None and durable[0] == key and durable[1] is winner
            )
            if not holds_provisional and not holds_durable:
                consumers.discard(runner_id)
                continue
            matches_key = (
                assume_runner_key[1] == key
                if assume_runner_key is not None and runner_id == assume_runner_key[0]
                else self._runner_matches_key(runner, key)
            )
            # A peer can remeasure the replacement under the same hash.
            # Only the durable owner must still hold this exact winner.
            if (
                not holds_provisional
                and provisional is not None
                and provisional[0] != key
                and provisional[0] in winners
                and not matches_key
            ):
                has_live = True
                superseded = True
            elif matches_key:
                has_live = True
                superseded = False
                break
        if not consumers and self._alias_key_consumers.get(consumer_key) is consumers:
            del self._alias_key_consumers[consumer_key]
        if dead_entries is None and pending:
            self._invalidate_detached_entries(pending)
        return superseded, has_live

    def _retire_winner_alias(
        self, identity: tuple | None, key: ProfilingCacheKey, expected_winner: tuple
    ) -> bool:
        winners = (
            self.profiling_cache
            if identity is None
            else self._winner_partitions.get(identity)
        )
        # Another runner with the same hash may have replaced this entry.
        if winners is None or winners.get(key) is not expected_winner:
            return False
        if self._has_live_alias_consumer(identity, key, expected_winner):
            return False
        # A consumer's __hash__ can reenter the tuner and replace the winner.
        if winners.get(key) is not expected_winner:
            return False
        winners.pop(key)
        ranked = (
            self._ranked_tactics_cache
            if identity is None
            else self._ranked_tactics_partitions.get(identity)
        )
        if ranked is not None:
            ranked.pop(key, None)
        self._forget_winner_metadata(identity, key)
        self._invalidate_served_configs(key.collective_ranks, key.custom_op)
        return True

    def _create_runner_alias_entry(
        self, runner_id: int, runner: TunableRunner
    ) -> _RunnerAliasEntry | None:
        entry = self._runner_alias_keys.get(runner_id)
        if entry is not None:
            if entry[0]() is runner:
                return entry
            del self._runner_alias_keys[runner_id]
            self._detach_runner_alias_entry(runner_id, entry)

        def _on_runner_gc(dead_ref: weakref.ref) -> None:
            # Forget ownership only. A fresh runner can reuse the value-hashed
            # winner. Never wait for user code running under the tuner lock.
            tuner = tuner_ref()
            if tuner is None:
                return
            if not tuner._lock.acquire(blocking=False):
                tuner._stale_runner_alias_refs.append((runner_id, dead_ref))
                return
            try:
                cur = tuner._runner_alias_keys.get(runner_id)
                if cur is not None and cur[0] is dead_ref:
                    del tuner._runner_alias_keys[runner_id]
                    tuner._detach_runner_alias_entry(runner_id, cur)
            finally:
                tuner._lock.release()

        try:
            tuner_ref = weakref.ref(self)
            runner_ref = weakref.ref(runner, _on_runner_gc)
        except TypeError:
            return None
        entry = self._runner_alias_keys[runner_id] = (runner_ref, {}, {})
        return entry

    def _attach_promoted_consumer(
        self, identity, winners, key, winner, runner_id, runner
    ):
        entry = self._create_runner_alias_entry(runner_id, runner)
        if entry is None:
            return
        _, durable, provisional = entry
        slot = (identity, key.collective_ranks, key.key_fields)
        # A retired key can be reinserted with the same interned tuple.
        # Check both ownership and identity, even for an existing durable hit.
        for aliases in (provisional, durable):
            previous = aliases.get(slot)
            if previous is None:
                continue
            old_key, old_winner = previous
            consumers = self._alias_key_consumers.get((identity, old_key), ())
            if winners.get(old_key) is old_winner and runner_id in consumers:
                if aliases is durable:
                    return
                continue
            del aliases[slot]
            self._detach_runner_consumer(
                identity, old_key, runner_id, durable, provisional, slot
            )
            if (
                aliases is provisional
                and slot in durable
                and durable[slot][0] != old_key
                and old_key in winners
            ):
                # A remeasured replacement may still have hidden the durable
                # winner. Dropping this slot can make it visible again.
                self._invalidate_served_configs(key.collective_ranks, key.custom_op)
        # Record the key accepted at hit time, even if the runner has since
        # mutated. Only the liveness scan checks its current hash.
        durable[slot] = (key, winner)
        self._alias_key_consumers.setdefault((identity, key), set()).add(runner_id)

    def _promote_hit_entry(self, identity, winners, hit):
        key, winner, _, consumers, _ = hit
        for runner_id, ref in consumers.items():
            runner = ref()
            if runner is not None:
                self._attach_promoted_consumer(
                    identity, winners, key, winner, runner_id, runner
                )

    def _promote_key_hit_consumers(self, identity, key):
        winners = (
            self.profiling_cache
            if identity is None
            else self._winner_partitions.get(identity)
        )
        if not winners:
            return
        # After a shared tuple becomes unique again, hits for the same key
        # can coexist in both tables until the next ownership check.
        vid = id(winners.get(key))
        hit = winners._hit_consumers.get(vid)
        if hit is not None and hit[0] == key:
            del winners._hit_consumers[vid]
            self._promote_hit_entry(identity, winners, hit)
        hit = winners._key_hit_consumers.pop(key, None)
        if hit is not None:
            self._promote_hit_entry(identity, winners, hit)

    def _promote_slot_hit_consumers(self, identity, key):
        winners = (
            self.profiling_cache
            if identity is None
            else self._winner_partitions.get(identity)
        )
        if winners and (winners._hit_consumers or winners._key_hit_consumers):
            for alias in tuple(winners._slot_keys.get(winners._alias_slot(key), ())):
                self._promote_key_hit_consumers(identity, alias)

    def _record_runner_alias(
        self,
        identity: tuple | None,
        key: ProfilingCacheKey,
        winner: tuple,
        runner: TunableRunner | None,
        *,
        provisional: bool = False,
    ) -> None:
        """Track accepted winners and retire hashes no live runner still uses."""
        if runner is None:
            return
        with self._lock:
            self._drain_stale_runner_alias_refs()
            self._promote_slot_hit_consumers(identity, key)
            runner_id = id(runner)
            entry = self._create_runner_alias_entry(runner_id, runner)
            if entry is None:
                return
            _, durable_keys, provisional_keys = entry
            slot = (identity, key.collective_ranks, key.key_fields)
            consumer_key = (identity, key)
            cur_durable = durable_keys.get(slot)
            prev_prov = provisional_keys.get(slot)
            current = prev_prov if provisional else cur_durable
            if (
                current is not None
                and current[0] == key
                and current[1] is winner
                and (provisional or prev_prov is None)
                and runner_id in self._alias_key_consumers.get(consumer_key, ())
            ):
                return

            # The runner already mutated before lookup. Compare its last
            # accepted key with its current identity across publication.
            prior_key = (
                prev_prov[0]
                if prev_prov is not None
                else (cur_durable[0] if cur_durable is not None else None)
            )
            prior_runner = (runner_id, prior_key)
            # Switching durable keys can hide the old one even if a peer
            # with a provisional replacement keeps it in the winner cache.
            old_durable = (
                cur_durable
                if not provisional and cur_durable is not None and cur_durable[0] != key
                else None
            )
            old_was_superseded = (
                old_durable is not None
                and self._alias_superseded_status(
                    identity, *old_durable, assume_runner_key=prior_runner
                )[0]
            )

            # A durable hit can reveal its key. A provisional hit can hide
            # the runner's previous durable key without retiring either one.
            durable = cur_durable if provisional else (key, winner)
            if provisional and durable is not None and durable[0] == key:
                durable = None
            was_superseded = (
                durable is not None
                and self._alias_superseded_status(
                    identity, *durable, assume_runner_key=prior_runner
                )[0]
            )

            current_winners = (
                self.profiling_cache
                if identity is None
                else self._winner_partitions.get(identity)
            )
            if current_winners is None or current_winners.get(key) is not winner:
                return

            # Publish both sides of the new ownership before testing old keys.
            if provisional:
                provisional_keys[slot] = (key, winner)
            else:
                durable_keys[slot] = (key, winner)
                provisional_keys.pop(slot, None)
            self._alias_key_consumers.setdefault(consumer_key, set()).add(runner_id)

            # All aliases in this slot share collective_ranks and custom_op
            # (the first field of key_fields), hence the same served epoch.
            invalidated = False
            if old_durable is not None:
                self._detach_runner_consumer(
                    identity,
                    old_durable[0],
                    runner_id,
                    durable_keys,
                    provisional_keys,
                    slot,
                )
                invalidated = self._retire_winner_alias(identity, *old_durable)
            if prev_prov is not None and prev_prov[0] != key:
                self._detach_runner_consumer(
                    identity,
                    prev_prov[0],
                    runner_id,
                    durable_keys,
                    provisional_keys,
                    slot,
                )
                invalidated |= self._retire_winner_alias(identity, *prev_prov)
            if not invalidated and (
                (
                    durable is not None
                    and was_superseded != provisional
                    and self._alias_superseded_status(identity, *durable)[0]
                    == provisional
                )
                or (
                    old_durable is not None
                    and not old_was_superseded
                    and self._alias_superseded_status(identity, *old_durable)[0]
                )
            ):
                self._invalidate_served_configs(key.collective_ranks, key.custom_op)

    def _snapshot_key_consumers(
        self,
        identity: tuple | None,
        winners: _WinnerSourceDict,
        key: ProfilingCacheKey,
        old_winner: tuple,
        preserved: dict[
            tuple[tuple | None, ProfilingCacheKey],
            dict[int, tuple[weakref.ref, bool, bool]],
        ],
    ) -> None:
        """Capture live Tier-1 and Tier-2 consumers before a same-key replacement."""
        self._drain_stale_runner_alias_refs()
        captured = preserved.setdefault((identity, key), {})
        slot = (identity, key.collective_ranks, key.key_fields)
        consumer_key = (identity, key)
        consumers = self._alias_key_consumers.get(consumer_key)
        dead_entries: list[tuple[int, _RunnerAliasEntry]] = []
        if consumers:
            for runner_id in tuple(consumers):
                entry = self._runner_alias_keys.get(runner_id)
                peer = entry[0]() if entry is not None else None
                if entry is not None and peer is None:
                    del self._runner_alias_keys[runner_id]
                    self._unlink_runner_alias_entry(runner_id, entry)
                    dead_entries.append((runner_id, entry))
                    continue
                if entry is None or peer is None:
                    continue
                ref, durable_keys, provisional_keys = entry
                durable = durable_keys.get(slot)
                provisional = provisional_keys.get(slot)
                holds_durable = (
                    durable is not None
                    and durable[0] == key
                    and durable[1] is old_winner
                )
                holds_provisional = (
                    provisional is not None
                    and provisional[0] == key
                    and provisional[1] is old_winner
                )
                if holds_durable or holds_provisional:
                    prev = captured.get(runner_id)
                    if prev is not None and prev[0]() is peer:
                        captured[runner_id] = (
                            ref,
                            prev[1] or holds_durable,
                            prev[2] or holds_provisional,
                        )
                    else:
                        captured[runner_id] = (ref, holds_durable, holds_provisional)
        if dead_entries:
            self._invalidate_detached_entries(dead_entries)
        if winners._track_aliases:
            for hit in (
                winners._hit_consumers.get(id(old_winner)),
                winners._key_hit_consumers.get(key),
            ):
                if hit is None or hit[0] != key or hit[1] is not old_winner:
                    continue
                for runner_id, ref in hit[3].items():
                    peer = ref()
                    if peer is not None:
                        prev = captured.get(runner_id)
                        if prev is not None and prev[0]() is peer:
                            captured[runner_id] = (prev[0], True, prev[2])
                        else:
                            captured[runner_id] = (ref, True, False)

    def _is_current_winner_target(
        self,
        publish_store: Any,
        identity: tuple | None,
        winners: _WinnerSourceDict,
        provisional_map: dict | None,
    ) -> bool:
        current_winners = (
            self.profiling_cache
            if identity is None
            else self._winner_partitions.get(identity)
        )
        return (
            self._active_managed_store is publish_store
            and self._winner_cache_identity() == identity
            and current_winners is winners
            and self._v2_local.provisional is provisional_map
        )

    def _transfer_alias_consumers(
        self,
        identity: tuple | None,
        winners: _WinnerSourceDict,
        key: ProfilingCacheKey,
        winner: tuple,
        captured: dict[int, tuple[weakref.ref, bool, bool]] | None,
        *,
        exclude_runner: TunableRunner | None,
        provisional: bool,
        publish_store: Any,
        provisional_map: dict | None,
    ) -> None:
        """Transfer matching live consumers of a replaced same-key winner."""
        if not captured:
            return
        slot = (identity, key.collective_ranks, key.key_fields)
        for ref, held_durable, held_provisional in captured.values():
            peer = ref()
            if peer is None or peer is exclude_runner:
                continue
            matches_key = self._runner_matches_key(peer, key)
            # A consumer's __hash__ can reenter the tuner and replace or drop winner.
            if (
                not self._is_current_winner_target(
                    publish_store, identity, winners, provisional_map
                )
                or winners.get(key) is not winner
            ):
                return
            peer_id = id(peer)
            existing = self._runner_alias_keys.get(peer_id)
            if existing is not None and existing[0]() is not peer:
                del self._runner_alias_keys[peer_id]
                self._detach_runner_alias_entry(peer_id, existing)
                existing = None
            if (
                not self._is_current_winner_target(
                    publish_store, identity, winners, provisional_map
                )
                or winners.get(key) is not winner
            ):
                return
            existing_prov = existing[2].get(slot) if existing is not None else None
            has_other_live_prov = (
                existing_prov is not None
                and existing_prov[0] != key
                and winners.get(existing_prov[0]) is existing_prov[1]
                and peer_id
                in self._alias_key_consumers.get((identity, existing_prov[0]), ())
            )
            if not matches_key:
                # Keep durable fallback ownership only for a mutated peer whose
                # active replacement in this slot is still provisional.
                if (
                    provisional
                    or not held_durable
                    or held_provisional
                    or not has_other_live_prov
                ):
                    continue
            entry = self._create_runner_alias_entry(peer_id, peer)
            if entry is None:
                continue
            _, durable_keys, provisional_keys = entry
            cur_durable = durable_keys.get(slot)
            has_other_live_durable = (
                cur_durable is not None
                and cur_durable[0] != key
                and winners.get(cur_durable[0]) is cur_durable[1]
                and peer_id
                in self._alias_key_consumers.get((identity, cur_durable[0]), ())
            )
            # A provisional replacement must not displace a live durable
            # fallback, even when another runner just measured it durably.
            if provisional or (
                held_provisional and not held_durable and has_other_live_durable
            ):
                if has_other_live_prov:
                    continue
                if existing_prov is not None and existing_prov[0] != key:
                    del provisional_keys[slot]
                    self._detach_runner_consumer(
                        identity,
                        existing_prov[0],
                        peer_id,
                        durable_keys,
                        provisional_keys,
                        slot,
                    )
                provisional_keys[slot] = (key, winner)
                self._alias_key_consumers.setdefault((identity, key), set()).add(
                    peer_id
                )
                continue
            for aliases in (provisional_keys, durable_keys):
                previous = aliases.get(slot)
                if previous is None:
                    continue
                old_key, old_w = previous
                if (
                    aliases is provisional_keys
                    and old_key != key
                    and winners.get(old_key) is old_w
                    and peer_id
                    in self._alias_key_consumers.get((identity, old_key), ())
                ):
                    continue
                del aliases[slot]
                self._detach_runner_consumer(
                    identity, old_key, peer_id, durable_keys, provisional_keys, slot
                )
            durable_keys[slot] = (key, winner)
            self._alias_key_consumers.setdefault((identity, key), set()).add(peer_id)

    def _cache_profile_result(
        self,
        key: ProfilingCacheKey,
        profile,
        tuning_config,
        tactic,
        selection,
        *,
        profiling_candidates: _ProfilingCandidates | None = None,
        runner: TunableRunner | None = None,
        preserved_consumers: dict | None = None,
    ) -> bool:
        """Return whether the in-memory winner was published, independent of disk I/O."""
        with self._lock:
            policy = self._profiling_policy(tuning_config)
            publish_store = self._active_managed_store
            identity = self._winner_cache_identity()
            winner = (tactic, profile)
            winners = self._winner_partition(identity)
            provisional_map = self._v2_local.provisional
            provisional = provisional_map is not None
            captured: dict[int, tuple[weakref.ref, bool, bool]] = {}
            if preserved_consumers:
                captured.update(preserved_consumers.get((identity, key), {}))
            old_winner = winners.get(key)
            if old_winner is not None:
                old_provisional = self._is_provisional_winner(identity, key, old_winner)
                if old_winner is not winner or old_provisional != provisional:
                    old_selection = self._profiling_cache_selections.get(
                        (identity, key)
                    )
                    self._snapshot_key_consumers(
                        identity, winners, key, old_winner, {(identity, key): captured}
                    )
                    if (
                        not self._is_current_winner_target(
                            publish_store, identity, winners, provisional_map
                        )
                        or winners.get(key) is not old_winner
                        or self._profiling_cache_selections.get((identity, key))
                        is not old_selection
                        or self._is_provisional_winner(identity, key, old_winner)
                        != old_provisional
                    ):
                        return False
                    self._alias_key_consumers.pop((identity, key), None)
                    if old_winner is winner and winners._track_aliases:
                        winners._key_hit_consumers.pop(key, None)
                        hit = winners._hit_consumers.get(id(winner))
                        if hit is not None and hit[0] == key:
                            winners._hit_consumers.pop(id(winner), None)
            winners[key] = winner
            # Only ranks in the profiled collective invalidate their warm shapes.
            # The group reducing timings can be a separate Gloo group.
            self._invalidate_served_configs(key.collective_ranks, key.custom_op)
            self._profiling_cache_policies[(identity, key)] = policy
            candidate_keys = None
            if profiling_candidates is not None:
                self._profiling_cache_candidates[(identity, key)] = profiling_candidates
                candidate_keys = profiling_candidates.file_keys
                if candidate_keys is not None:
                    selection["candidate_keys"] = candidate_keys
            self._profiling_cache_selections[(identity, key)] = selection
            self._dirty_seq += 1
            if provisional_map is not None:
                provisional_map[(identity, key)] = winner
                if identity is None:
                    self._provisional_winners[key] = winner
                else:
                    self._partition_provisional_winners[(identity, key)] = winner
            else:
                self._dirty = True
                if identity is None:
                    self._provisional_winners.pop(key, None)
                    self._clear_rejected_profile(identity, key)
                else:
                    self._partition_provisional_winners.pop((identity, key), None)
            self._record_runner_alias(
                identity, key, winner, runner, provisional=provisional
            )
            if (
                not self._is_current_winner_target(
                    publish_store, identity, winners, provisional_map
                )
                or winners.get(key) is not winner
            ):
                return False
            self._transfer_alias_consumers(
                identity,
                winners,
                key,
                winner,
                captured,
                exclude_runner=runner,
                provisional=provisional,
                publish_store=publish_store,
                provisional_map=provisional_map,
            )
            if (
                not self._is_current_winner_target(
                    publish_store, identity, winners, provisional_map
                )
                or winners.get(key) is not winner
            ):
                return False
            if provisional:
                return True
            store = publish_store
            if store is not None:
                file_key = key.file_key
                record = _ManagedCacheRecord(
                    key.runner_class_name,
                    _tactic_to_json(tactic),
                    policy,
                    candidate_keys,
                )
                store.publish(
                    file_key,
                    record.runner,
                    record.tactic,
                    key_fields=key.key_fields,
                    profiling_policy=policy,
                    candidate_keys=candidate_keys,
                )
                rejected = self._rejected_bucket(identity, key.collective_ranks)
                if rejected and file_key in rejected:
                    # publish() is best-effort. Check the file, not a lookup memo,
                    # before lifting a rejection or replacing a sibling's record.
                    try:
                        if (
                            store._read_record(store._entry_path(file_key), file_key)
                            != record
                        ):
                            return True
                    except Exception:
                        return True
                    self._clear_rejected_profile(identity, key)
                memo = (str(store.root), store.env_hash, key.key_fields)
                self._managed_decoded[memo] = record._replace(tactic=tactic)
            return True

    def rank_tactics(
        self,
        custom_op: str,
        runners: list[TunableRunner],
        tuning_config: TuningConfig,
        inputs: list[torch.Tensor],
        k: int = 1,
        **kwargs,
    ) -> list[Any]:
        """Return up to ``k`` tactics for ``runners[0]``, ordered best-first.

        Outside tuning mode (or when ``k == 1``), this matches ``choose_one``
        and returns a single cached / fallback tactic. During tuning with
        ``k > 1``, every valid tactic is profiled once; the winner is cached
        under the same key as ``choose_one``, and the top ``k`` by measured
        time are returned for callers that need a shortlist (e.g. multi-stage
        compound-tactic refinement). With ``k > 1``, ``tie_tolerance`` does not
        apply: the fastest measured tactic is cached.
        """
        if self.is_tuning_mode and _tune_process_group is not None:
            _check_tuning_group_phase(
                "operation",
                (
                    "rank_tactics",
                    custom_op,
                    [type(r).__name__ for r in runners],
                    custom_op in self._effective_skip_ops,
                    k,
                ),
            )
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if len(runners) != 1:
            raise ValueError(
                f"rank_tactics requires exactly one runner, got {len(runners)} "
                f"for op '{custom_op}'"
            )

        if self._v2_local.replay_report is not None and self.is_tuning_mode:
            raise RuntimeError("replay diagnostics forbid tuning")

        if k == 1 or not self.is_tuning_mode:
            _, tactic = self.choose_one(
                custom_op, runners, tuning_config, inputs, **kwargs
            )
            return [-1 if tactic is None else tactic]

        if custom_op in self._effective_skip_ops:
            logger.debug(
                f"[AutoTuner]: Skipping ranking for '{custom_op}' "
                f"(in skip_ops). Using fallback tactic."
            )
            return [-1]

        with self._lock:
            if self._tuning_overrides_active:
                tuning_config = self._apply_tuning_overrides(tuning_config)
            if self._effective_measure_policy is not None:
                tuning_config = self._apply_measure_policy(
                    tuning_config, self._effective_measure_policy
                )

            plan_error = None
            # Read before enumeration, as choose_one() does, so a pool that
            # changes during preparation is ranked again on the next pass.
            tactic_key = None
            cache_key: ProfilingCacheKey | None = None
            override_hit: tuple[int, str, Any, str] | None = None
            override_plan: tuple[str, Any] | None = None
            try:
                input_shapes = tuple(self._get_input_sizes(inputs))
                profiles = self._generate_optimization_profiles(tuning_config, inputs)
                runner = runners[0]
                tactic_key = runner.get_tactic_cache_key(inputs)
                runner_arg_names = {
                    param.name
                    for param in inspect.signature(runner.forward).parameters.values()
                }

                nearest_profile = self._find_nearest_profile(
                    input_shapes, tuning_config
                )
                try:
                    profile = next(
                        candidate
                        for candidate in profiles
                        if self._find_nearest_profile(
                            candidate.get_opt_shapes(), tuning_config
                        )
                        == nearest_profile
                    )
                except StopIteration as e:
                    raise RuntimeError(
                        f"No optimization profile for mapped shapes {nearest_profile} "
                        f"while ranking '{custom_op}'"
                    ) from e

                cache_key = AutoTuner._get_cache_key(
                    custom_op,
                    runner,
                    profile.get_opt_shapes(),
                    tuning_config,
                    runner.get_cache_key_extras(inputs),
                )
                if self._has_active_tactic_overrides():
                    override_hit = self._lookup_tactic_override(
                        custom_op,
                        runners,
                        [(0, cache_key)],
                        inputs,
                        blocked=lambda rn, tac: self._blocklist.is_blocked(
                            custom_op, rn, tac
                        ),
                        rejections=None,
                        validation_profile=profile,
                    )
                    if override_hit is not None and _tune_process_group is not None:
                        override_plan = (
                            override_hit[1],
                            runner.get_tactic_identity(inputs, override_hit[2]),
                        )

            except (_TuningGroupError, _StickyCudaError):
                raise
            except Exception as exc:
                if _tune_process_group is None:
                    raise
                plan_error = f"{type(exc).__name__}: {exc}"

            _check_tuning_group_phase(
                ("ranking_profile", custom_op),
                (self._profiling_policy(tuning_config), override_plan),
                plan_error,
            )
            assert cache_key is not None
            # A shortlist is reused only for the same measurement policy and
            # the same declared tactic pool (see get_tactic_cache_key).
            shortlist_identity = (self._profiling_policy(tuning_config), tactic_key)
            ranked_cache = self._ranked_cache()
            if override_hit is not None:
                local_hit = True
                hit_shortlist: tuple[Any, ...] = (override_hit[2],)
            else:
                cached = ranked_cache.get(cache_key)
                local_hit = cached is not None and cached[0] == shortlist_identity
                hit_shortlist = (
                    cached[1][:k] if local_hit and cached is not None else ()
                )
            discard_signals = None
            if _tune_process_group is not None:
                discard_signals = self._discard_change_signals(
                    custom_op, runners, profile.get_opt_shapes(), tuning_config, inputs
                )
            if _all_ranks_hit_cache(
                local_hit,
                (type(runner).__name__, k, hit_shortlist) if local_hit else None,
                identity_runner=(runner, inputs) if local_hit else None,
                selection_kind="ranking",
                signals=discard_signals,
            ):
                if override_hit is not None:
                    log_key = (custom_op, override_hit[1], override_hit[3])
                    if log_key not in self._logged_override_hits:
                        self._logged_override_hits.add(log_key)
                        logger.info(
                            f"[Autotuner]: Using tactic override for {custom_op} "
                            f"(runner={override_hit[1]}, source={override_hit[3]})"
                        )
                else:
                    with self._lock:
                        identity = self._winner_cache_identity()
                        winners = (
                            self.profiling_cache
                            if identity is None
                            else self._winner_partitions.get(identity)
                        )
                        winner = winners.get(cache_key) if winners is not None else None
                        if winner is not None:
                            self._record_runner_alias(
                                identity,
                                cache_key,
                                winner,
                                runner,
                                provisional=self._is_provisional_winner(
                                    identity, cache_key, winner
                                ),
                            )
                return list(hit_shortlist)
            ranked_cache.pop(cache_key, None)
            discarded_consumers: dict = {}
            if _tune_process_group is not None:
                self._discard_profile_cache(
                    custom_op,
                    runners,
                    profile.get_opt_shapes(),
                    tuning_config,
                    inputs,
                    group_changed_signals=discard_signals,
                    preserved_consumers=discarded_consumers,
                )

            tensors = None
            input_preparation_oom = False
            input_error = None
            profile_discard_signals = None
            try:
                # As in choose_one(): a warm shortlist hit is safe during an
                # outer capture, but synthesis or profiling would mutate the
                # caller's graph, so a miss there fails instead of falling back.
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "AutoTuner profiling cannot begin during an active outer CUDA Graph capture"
                    )
                tensors = self._prepare_input_tensors(profile, inputs)
                if tuning_config.inputs_pre_hook is not None:
                    tensors = tuning_config.inputs_pre_hook(tensors)
                    if not isinstance(tensors, list):
                        tensors = list(tensors)
                if _tune_process_group is not None:
                    profile_discard_signals = self._discard_change_signals(
                        custom_op,
                        runners,
                        profile.get_opt_shapes(),
                        tuning_config,
                        inputs,
                        profile_inputs=tensors,
                    )
            except (torch.cuda.OutOfMemoryError, MemoryError):
                if _tune_process_group is None:
                    raise
                input_preparation_oom = True
                tensors = None
            except (_TuningGroupError, _StickyCudaError):
                raise
            except Exception as exc:
                if _tune_process_group is None:
                    raise
                input_error = f"{type(exc).__name__}: {exc}"
                tensors = None

            # Ranking can run inside another runner's get_valid_tactics().
            # Every rank must leave preparation before nested timing reduces.
            if _sync_oom_across_tune_group(
                input_preparation_oom,
                phase=("ranking_inputs", custom_op),
                error=input_error,
                signals=profile_discard_signals,
            ):
                tensors = None
                raise MemoryError("OOM during tactic-ranking input preparation")

            assert tensors is not None
            if _tune_process_group is not None:
                self._discard_profile_cache(
                    custom_op,
                    runners,
                    profile.get_opt_shapes(),
                    tuning_config,
                    inputs,
                    profile_inputs=tensors,
                    group_changed_signals=profile_discard_signals,
                    preserved_consumers=discarded_consumers,
                )
            runner_preparation_oom = False
            runner_error = None
            valid_tactics = []
            try:
                with self._active_tuning_op_scope(custom_op):
                    valid_tactics = runner.get_valid_tactics(tensors, profile)
                valid_tactics = self._blocklist.filter(custom_op, runner, valid_tactics)
                valid_tactics = _apply_candidate_budget(
                    runner, tensors, profile, valid_tactics, 1
                )
            except (torch.cuda.OutOfMemoryError, MemoryError):
                if _tune_process_group is None:
                    raise
                runner_preparation_oom = True
                tensors = None
            except (_TuningGroupError, _StickyCudaError):
                raise
            except Exception as exc:
                if _tune_process_group is None:
                    raise
                runner_error = f"{type(exc).__name__}: {exc}"
                tensors = None

            if _sync_oom_across_tune_group(
                runner_preparation_oom,
                phase=("ranking_candidates", custom_op),
                selection=(valid_tactics, False),
                error=runner_error,
                identity_runner=(runner, tensors),
                selection_kind="candidates",
            ):
                tensors = None
                raise MemoryError("OOM during tactic-ranking candidate preparation")

            try:
                if valid_tactics and "do_preparation" in runner_arg_names:
                    runner(tensors, tactic=-1, do_preparation=True, **kwargs)
            except (torch.cuda.OutOfMemoryError, MemoryError):
                if _tune_process_group is None:
                    raise
                runner_preparation_oom = True
                tensors = None
            except (_TuningGroupError, _StickyCudaError):
                raise
            except Exception as exc:
                if _tune_process_group is None:
                    raise
                runner_error = f"{type(exc).__name__}: {exc}"
                tensors = None

            if _sync_oom_across_tune_group(
                runner_preparation_oom,
                phase=("ranking_prepared", custom_op),
                error=runner_error,
            ):
                tensors = None
                raise MemoryError("OOM during tactic-ranking runner preparation")

            if not valid_tactics:
                return [-1]

            scored: list[tuple[float, Any]] = []
            for tac in valid_tactics:
                try:
                    time_measured = self._profile_single_kernel(
                        runner, tensors, tac, tuning_config, **kwargs
                    )
                except Exception as e:
                    logger.debug(
                        f"[Autotuner]: Skipping tactic {runner} {tac} while "
                        f"ranking {custom_op}: {e}"
                    )
                    self._stop_on_lost_cuda_context(e, custom_op, runner, tac, tensors)
                    time_measured = float("inf")
                scored.append((time_measured, tac))

            scored.sort(key=lambda item: item[0])
            ranked = [
                tac for time_measured, tac in scored if time_measured < float("inf")
            ]
            if not ranked:
                return [-1]

            cache_key = self._get_cache_key(
                custom_op,
                runner,
                profile.get_opt_shapes(),
                tuning_config,
                runner.get_cache_key_extras(tensors),
            )
            if _tune_process_group is None:
                self._discard_profile_cache(
                    custom_op,
                    runners,
                    profile.get_opt_shapes(),
                    tuning_config,
                    inputs,
                    profile_inputs=tensors,
                    republish_key=cache_key.file_key,
                    preserved_consumers=discarded_consumers,
                )
            # Publish coverage using the prepared runner's hash, the
            # tactic-pool signature read before enumeration (matching
            # choose_one), and whether default tactic -1 participated so
            # v1->v1 warm reuse stays intact while autotune_v2() consumers
            # still compare -1 when it was not ranked.
            profiling_candidates = _ProfilingCandidates.from_runners(
                runners,
                inputs,
                [tactic_key],
                race_default=-1 in valid_tactics,
            )
            published = self._cache_profile_result(
                cache_key,
                profile,
                tuning_config,
                ranked[0],
                self._selection_record([t for t, _ in scored], 0),
                profiling_candidates=profiling_candidates,
                runner=runner,
                preserved_consumers=discarded_consumers,
            )
            if published:
                self._ranked_cache()[cache_key] = (shortlist_identity, tuple(ranked))

            _check_tuning_group_phase(
                ("ranking_selection", custom_op),
                (type(runner).__name__, k, ranked[:k]),
                identity_runner=(runner, inputs) if _tune_process_group else None,
                selection_kind="ranking",
            )
            return ranked[:k]

    def _stop_on_lost_cuda_context(
        self,
        error: Exception,
        custom_op: str,
        runner: TunableRunner,
        tactic: Any,
        inputs: list[Any],
    ) -> None:
        """Stop tuning once the CUDA context is unusable after a failed tactic.

        Every later CUDA call in the process fails then, so skipping the tactic
        only moves the failure to an unrelated runner. A tuning-group member
        stops too: it cannot rejoin the per-tactic reduces on a dead context.
        The faulting kernel may have run before the tactic, e.g. as the
        runner's preparation, so the message names where it was detected.
        """
        lost = _sticky_cuda_error()
        if lost is None:
            return
        detail = str(lost).partition("\n")[0]
        raise _StickyCudaError(
            f"[Autotuner]: the CUDA context is unusable ({detail}), detected when "
            f"{type(runner).__name__} tactic {tactic!r} failed while tuning "
            f"{custom_op} with input shapes {self._get_input_sizes(inputs)}; every "
            "later CUDA call in this process fails."
        ) from error

    def _get_input_sizes(self, inputs: list[Any]) -> tuple[tuple[int, ...], ...]:
        """Return ``torch.Size`` for each input, using ``(0,)`` for non-Tensor values."""
        return tuple(
            tuple(tensor.size()) if isinstance(tensor, torch.Tensor) else (0,)
            for tensor in inputs
        )

    def _profile_single_kernel(
        self,
        runner: TunableRunner,
        inputs: list[torch.Tensor],
        tactic: Any,
        tuning_config: TuningConfig,
        input_tensor_batches: list[list[Any]] | None = None,
        *,
        stop_above: float = float("inf"),
        **kwargs,
    ) -> float:
        """Profile a single kernel implementation for performance measurement.

        Args:
            runner (TunableRunner): The runner implementation to profile
            inputs (List[torch.Tensor]): Input tensors for the kernel
            tactic (int): Tactic ID to use for this profiling run
            tuning_config (TuningConfig): Tuning configuration
            stop_above (float): Early-stop threshold in ms, see
                ``TuningConfig.early_stop_ratio``.

        Returns:
            Execution time in milliseconds. Cold-L2 profiling returns the
            median isolated-invocation latency (per launch for a cold chain).
            Hot graph profiling can opt
            into individual-call intervals; otherwise hot profiling averages
            back-to-back invocations.

        Note:
            The method performs warmup runs, then measures multiple iterations.
            Stream synchronization and delays are used to ensure accurate
            timing.

            All runner invocations inside this method (warmup + measurement)
            execute under ``_profile_measurement_scope`` so that runners can
            consult ``is_in_profile_measurement()`` to apply consistent
            allocation behavior across tactics.  This is what unbiases the
            autotuner's tactic comparison for runners whose normal
            (non-profiling) path uses preallocated buffers sized for a
            specific tile_size: during the measurement window every tactic
            sees the same per-call allocation overhead, and the autotuner
            picks based on intrinsic kernel time.
        """
        if self._v2_local.replay_report is not None:
            raise RuntimeError("replay diagnostics forbid profiling")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "autotune measurement cannot run inside a CUDA graph "
                "capture: it synchronizes and may capture its own graph "
                "(nested capture is forbidden).  Tune before capture, not "
                "inside it -- close the autotune_v2/autotune context before "
                "the framework captures the model."
            )

        # MeasurementPolicy(timer="cupti") routes to per-iteration GPU-span
        # measurement; "auto"/"events" (and cupti-python unavailable) use
        # the historical CUDA-event window below.  Resolved once here so
        # both the routing decision and pure_profile's delay-kernel skip
        # see the same policy.
        measure_policy = self._effective_measure_policy

        profiling_repeat = self._get_profiling_repeat(tuning_config)

        stream = torch.cuda.current_stream()
        avg_time = float("inf")

        def cold_l2_profile(stream: torch.cuda.Stream, repeat: int) -> float:
            """Measure cold-L2 samples without charging for the L2 flush.

            A cold-chain sample is reported per launch, and chained samples
            are capped at ``_COLD_CHAIN_SAMPLE_BUDGET_MS`` of chain time.
            """
            profile_replays = (
                tuning_config.cuda_graph_profile_replays
                if tuning_config.use_cuda_graph
                else 1
            )
            if profile_replays < 1:
                raise ValueError("cuda_graph_profile_replays must be at least one")

            device = next(
                (
                    tensor.device
                    for tensor in inputs
                    if isinstance(tensor, torch.Tensor) and tensor.is_cuda
                ),
                None,
            )
            if device is None:
                raise ValueError("Cold-L2 profiling requires at least one CUDA tensor")

            # Twice L2 matches the standalone benchmark policy and prevents
            # static operands passed through kwargs (for example MoE weights)
            # from remaining resident between samples.
            l2_flush = make_l2_flush(
                2 * self._get_l2_cache_size_in_bytes(device.index), device
            )
            num_samples = repeat * profile_replays
            graph = torch.cuda.CUDAGraph() if tuning_config.use_cuda_graph else None
            chain = graph is not None and tuning_config.uses_cold_chain

            def _run_once(profile_inputs):
                runner(profile_inputs, tactic=tactic, **kwargs)

            captured_batches = (
                input_tensor_batches if chain else input_tensor_batches[-1:]
            )
            with torch.cuda.stream(stream):
                if graph is not None:
                    with torch.cuda.graph(graph, pool=profile_graph_pool()):
                        for profile_inputs in captured_batches:
                            _run_once(profile_inputs)
                    # Exercise the captured graph before collecting samples;
                    # every measured replay below is cold independently.
                    warm_start = torch.cuda.Event(enable_timing=True)
                    warm_end = torch.cuda.Event(enable_timing=True)
                    warm_start.record(stream)
                    graph.replay()
                    warm_end.record(stream)

                stream.synchronize()
                if chain:
                    chain_ms = max(warm_start.elapsed_time(warm_end), 1e-3)
                    num_samples = max(
                        1,
                        min(
                            num_samples,
                            int(self._COLD_CHAIN_SAMPLE_BUDGET_MS // chain_ms),
                        ),
                    )
                starts = [
                    torch.cuda.Event(enable_timing=True) for _ in range(num_samples)
                ]
                ends = [
                    torch.cuda.Event(enable_timing=True) for _ in range(num_samples)
                ]
                delay_kernel_time_usec = (
                    self._CUDA_GRAPH_DELAY_MICRO_SECS
                    if graph is not None
                    else self.stream_delay_micro_secs
                )

                def run_samples(begin: int, end: int) -> None:
                    # The delay kernel keeps host launch overhead out of the
                    # per-invocation measurements; one sync per batch.
                    if delay_kernel_time_usec > 0:
                        delay_kernel(delay_kernel_time_usec)
                    for sample_idx in range(begin, end):
                        l2_flush()
                        starts[sample_idx].record(stream)
                        if graph is not None:
                            graph.replay()
                        else:
                            _run_once(
                                input_tensor_batches[
                                    sample_idx % len(input_tensor_batches)
                                ]
                            )
                        ends[sample_idx].record(stream)
                    stream.synchronize()

                def median_of(count: int) -> float:
                    samples = [starts[i].elapsed_time(ends[i]) for i in range(count)]
                    return statistics.median(samples) / len(captured_batches)

                first = num_samples
                if (
                    graph is not None
                    and not chain
                    and tuning_config.early_stop_ratio is not None
                    and stop_above < float("inf")
                ):
                    first = min(num_samples, tuning_config.early_stop_samples)
                run_samples(0, first)
                if first < num_samples:
                    partial = median_of(first)
                    if partial > stop_above:
                        return partial
                    run_samples(first, num_samples)

            return median_of(num_samples)

        def pure_profile(stream: torch.cuda.Stream, repeat: int) -> float:
            graph = torch.cuda.CUDAGraph()

            if self._use_global_timer:
                start_ts = torch.empty(1, dtype=torch.int64, device="cuda")
                end_ts = torch.empty(1, dtype=torch.int64, device="cuda")

                def record_start():
                    self._record_global_timer(start_ts)

                def record_end():
                    self._record_global_timer(end_ts)

                def elapsed_time():
                    # GPU %globaltimer counts in ns; convert to ms to match the
                    # units of Torch.cuda.Event.elapsed_time()
                    return (end_ts.item() - start_ts.item()) / 1e6
            else:
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt = torch.cuda.Event(enable_timing=True)

                def record_start():
                    start_evt.record()

                def record_end():
                    end_evt.record()

                def elapsed_time():
                    return start_evt.elapsed_time(end_evt)

            def _run_kernels():
                for r in range(repeat):
                    runner(
                        input_tensor_batches[r % len(input_tensor_batches)],
                        tactic=tactic,
                        **kwargs,
                    )

            with torch.cuda.stream(stream):
                if tuning_config.use_cuda_graph:
                    with torch.cuda.graph(graph, pool=profile_graph_pool()):
                        _run_kernels()

                stream.synchronize()
                if (
                    tuning_config.use_cuda_graph
                    and tuning_config.use_cold_l2_graph_replay
                ):
                    # Exclude first-replay initialization from the timed sample.
                    graph.replay()
                    stream.synchronize()

                # Delay the profiled kernel launch to eliminate affects of host time overhead in profiling.
                # The events_no_delay timer skips it: the eager sustained
                # rate, host cost included, is exactly what it measures.
                if not (
                    measure_policy is not None
                    and measure_policy.timer == "events_no_delay"
                ):
                    delay_kernel_time_usec = (
                        self._CUDA_GRAPH_DELAY_MICRO_SECS
                        if tuning_config.use_cuda_graph
                        else self.stream_delay_micro_secs
                    )
                    if delay_kernel_time_usec > 0:
                        delay_kernel(delay_kernel_time_usec)

                if tuning_config.use_cuda_graph:
                    profile_replays = tuning_config.cuda_graph_profile_replays
                    if profile_replays < 1:
                        raise ValueError(
                            "cuda_graph_profile_replays must be at least one"
                        )
                    if profile_replays > 1:
                        for _ in range(profile_replays):
                            graph.replay()
                else:
                    profile_replays = 1

                record_start()

                if tuning_config.use_cuda_graph:
                    for _ in range(profile_replays):
                        graph.replay()
                else:
                    _run_kernels()

                record_end()
                stream.synchronize()

                return elapsed_time() / (repeat * profile_replays)

        # Run the timing under ``_profile_measurement_scope`` (so runners
        # can consult ``is_in_profile_measurement()``), then — if a
        # cross-rank group is set — all-reduce the measured time so every
        # rank's argmin picks the same tactic. Local GPU timing noise
        # otherwise causes per-rank tactic divergence that can deadlock
        # collective allocation paths (e.g. NCCL_WIN_COLL_SYMMETRIC). See
        # ``set_autotune_process_group``.
        #
        # Collective cardinality invariant: every rank MUST reach the
        # all-reduce below exactly once per ``_profile_single_kernel``
        # call. If one rank raises inside the measurement window and exits
        # without reducing while peers are still waiting, the next
        # tactic's reduce deadlocks. We therefore catch failures here,
        # mark this rank's ``avg_time`` as ``inf`` (so the tactic is
        # disqualified everywhere after the SUM), run the reduce
        # unconditionally, and then re-raise so the outer error-handling
        # path in ``choose_one`` still runs (logging, stats, OOM
        # fallback).
        profile_exc: Optional[BaseException] = None
        try:
            cupti_requested = (
                measure_policy is not None and measure_policy.timer == "cupti"
            )
            use_cupti = False
            cupti_error = None
            if cupti_requested:
                available = not self._cupti_disabled and _load_cupti() is not None
                use_cupti = _sync_cupti_status(int(not available)) == 0
            if use_cupti:
                try:
                    avg_time = self._profile_single_kernel_cupti(
                        runner, inputs, tactic, tuning_config, **kwargs
                    )
                except _CuptiInfraError as e:
                    cupti_error = e
                except BaseException as e:  # noqa: BLE001
                    profile_exc = e
                # Missing activity records can fail after execution. Agree on
                # fallback before any rank starts another round of launches.
                status = _sync_cupti_status(
                    2 if profile_exc is not None else int(cupti_error is not None)
                )
                if status == 2:
                    avg_time = float("inf")
                elif status == 1:
                    use_cupti = False
            if cupti_requested and not use_cupti:
                if not self._cupti_disabled:
                    reason = cupti_error or "CUPTI unavailable on a tuning rank"
                    logger.warning(
                        f"[Autotuner]: CUPTI activity tracing failed ({reason}); "
                        f"falling back to CUDA-event timing for the rest of "
                        f"this process.  NOTE: entries tuned in this session "
                        f"are event-timed even though the store identity says "
                        f"timer='cupti' -- re-tune without the conflicting "
                        f"profiler for faithful measurements."
                    )
                self._cupti_disabled = True
            if not use_cupti:
                delayed_events = tuning_config.use_cold_l2_cache or not (
                    (
                        tuning_config.use_cuda_graph
                        and tuning_config.use_cuda_graph_individual_timing
                    )
                    or (
                        measure_policy is not None
                        and measure_policy.timer == "events_no_delay"
                    )
                )
                delay_micro_secs = (
                    self._CUDA_GRAPH_DELAY_MICRO_SECS
                    if tuning_config.use_cuda_graph
                    else self.stream_delay_micro_secs
                )
                if delayed_events and delay_micro_secs > 0:
                    # Loading the delay helper after candidate warmup can skew
                    # the first candidate. Initialize it before warming inputs.
                    get_trtllm_utils_module()
                # Rotating input batches (up to ~3x L2 of clones under
                # cold_l2) are only used by the event path; allocating them
                # before the routing decision would double the transient
                # footprint alongside the CUPTI path's own flush buffer.
                if input_tensor_batches is None:
                    uses_profile_arena = bool(
                        tuning_config.profile_arena_input_indices
                        or tuning_config.value_aware_input_indices
                    )
                    input_tensor_batches = (
                        self._prepare_input_tensors_with_batches(inputs, tuning_config)
                        if uses_profile_arena or not tuning_config.use_cold_l2_cache
                        else [inputs]
                    )
                warmup = (
                    self.warmup
                    if tuning_config.profile_warmup is None
                    else tuning_config.profile_warmup
                )
                with _profile_measurement_scope():
                    # warm up, no timing
                    for _ in range(warmup):
                        runner(input_tensor_batches[-1], tactic=tactic, **kwargs)

                    if tuning_config.use_cold_l2_cache:
                        avg_time = cold_l2_profile(stream, profiling_repeat)
                    elif (
                        tuning_config.use_cuda_graph
                        and tuning_config.use_cuda_graph_individual_timing
                    ):
                        from ._graph_timing import profile_individual_graph_calls

                        avg_time = profile_individual_graph_calls(
                            lambda index: runner(
                                input_tensor_batches[index % len(input_tensor_batches)],
                                tactic=tactic,
                                **kwargs,
                            ),
                            repeat=profiling_repeat,
                            replays=tuning_config.cuda_graph_profile_replays,
                            record_global_timer=(
                                self._record_global_timer
                                if self._use_global_timer
                                else None
                            ),
                        )
                    else:
                        avg_time = pure_profile(stream, profiling_repeat)
        except BaseException as e:  # noqa: BLE001
            # Catch everything (incl. KeyboardInterrupt / SystemExit): this
            # rank must still reach the all-reduce below or peers already
            # waiting on it deadlock. The original error is re-raised after.
            avg_time = float("inf")
            profile_exc = e

        try:
            if _tune_process_group is not None:
                import torch.distributed as dist
                from torch.distributed.distributed_c10d import _get_object_coll_device

                device = _get_object_coll_device(_tune_process_group)
                time_tensor = torch.tensor(
                    [avg_time], dtype=torch.float64, device=device
                )
                dist.all_reduce(
                    time_tensor, op=dist.ReduceOp.SUM, group=_tune_process_group
                )
                avg_time = time_tensor.item() / dist.get_world_size(_tune_process_group)
        finally:
            # Re-raise even if the collective itself failed, so the original
            # profiling error is never masked by a secondary reduce error.
            if profile_exc is not None:
                try:
                    raise profile_exc
                finally:
                    # Break the frame -> exception -> traceback cycle, so the
                    # failed tactic's graph and its pool reference are freed
                    # when the caller handles the error, not at the next GC.
                    del profile_exc

        shapes = self._get_input_sizes(inputs)
        logger.debug(
            f"[Autotuner]: profiling {runner} {tactic}, shapes={shapes}, avg_time {avg_time}"
        )

        return avg_time

    def prepare_tactic_profile(
        self,
        inputs: list[Any],
        tuning_config: TuningConfig,
    ) -> tuple[TuningConfig, list[list[Any]]]:
        """Prepare one reusable input schedule shared by explicitly profiled tactics."""
        with self._lock:
            if self._tuning_overrides_active:
                tuning_config = self._apply_tuning_overrides(tuning_config)
            measure_policy = self._effective_measure_policy
            if measure_policy is not None:
                tuning_config = self._apply_measure_policy(
                    tuning_config, measure_policy
                )
            batches = self._prepare_input_tensors_with_batches(inputs, tuning_config)
            return tuning_config, batches

    def profile_tactic(
        self,
        runner: TunableRunner,
        inputs: list[Any],
        tactic: Any,
        tuning_config: TuningConfig,
        input_batches: list[list[Any]],
        **kwargs,
    ) -> float:
        """Measure using the config and schedule from ``prepare_tactic_profile``."""
        with self._lock:
            return self._profile_single_kernel(
                runner,
                inputs,
                tactic,
                tuning_config,
                input_tensor_batches=input_batches,
                **kwargs,
            )

    def _profile_single_kernel_cupti(
        self,
        runner: TunableRunner,
        inputs: list[torch.Tensor],
        tactic: Any,
        tuning_config: TuningConfig,
        **kwargs,
    ) -> float:
        """CUPTI variant of ``_profile_single_kernel``
        (``MeasurementPolicy(timer="cupti")``).

        Measures each iteration's GPU kernel span from CUPTI activity
        records instead of one CUDA-event window around the whole repeat
        loop.  Needs no delay kernel (GPU-side timestamps exclude host
        launch latency structurally) at the cost of a device synchronize
        per iteration.  Semantics: per-call *latency* span — internal gaps
        of a multi-kernel tactic are honestly included, queue-saturation
        effects are not (see ``MeasurementPolicy``).

        Cold-L2 is achieved by reading an L2-sized flush buffer once per
        iteration.  The read is a reduction KERNEL, so
        it is handed to ``_cupti_measure_spans`` as a prologue that runs and
        is synced BEFORE the correlation window opens; running it inside the
        window would fold ~100 us of flush into the tactic's measured span
        and bias selection.  Input-buffer rotation is not usable here
        because the CUDA-graph mode replays a single captured iteration,
        which binds the captured tensors.

        Raises:
            _CuptiInfraError: propagated from ``_cupti_measure_spans`` when
                tracing cannot initialize or returns no kernel records.
                ``_profile_single_kernel`` coordinates CUDA-event fallback
                across the tuning group.
        """

        def check_ready(error):
            if _sync_cupti_status(int(error is not None)):
                raise _CuptiInfraError(
                    error or "CUPTI initialization failed on another tuning rank"
                )

        with _profile_measurement_scope():
            graph = None
            l2_flush = None

            def prepare():
                nonlocal graph, l2_flush
                for _ in range(self.warmup):
                    runner(inputs, tactic=tactic, **kwargs)

                if tuning_config.use_cold_l2_cache:
                    device = next(
                        (t.device for t in inputs if isinstance(t, torch.Tensor)),
                        torch.device("cuda"),
                    )
                    l2_flush = make_l2_flush(
                        self._get_l2_cache_size_in_bytes() * 3, device
                    )

                if tuning_config.use_cuda_graph:
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=profile_graph_pool()):
                        runner(inputs, tactic=tactic, **kwargs)

            def run_iteration():
                if graph is None:
                    runner(inputs, tactic=tactic, **kwargs)
                else:
                    graph.replay()

            def prologue():
                # The flush launches a reduction kernel; exclude it from the span.
                if l2_flush is not None:
                    l2_flush()

            spans_ms = _cupti_measure_spans(
                run_iteration,
                self.repeat,
                prologue=prologue,
                check_ready=check_ready,
                prepare=prepare,
            )

        # Median, not mean: robust to first-iteration instrumentation
        # attach overhead and post-synchronize clock ramp.
        median_time = statistics.median(spans_ms)
        shapes = self._get_input_sizes(inputs)
        logger.debug(
            f"[Autotuner]: cupti-profiling {runner} {tactic}, shapes={shapes}, "
            f"median_time {median_time}"
        )
        return median_time

    def _generate_optimization_profiles(
        self, tuning_config: TuningConfig, inputs: list[torch.Tensor]
    ) -> list[OptimizationProfile]:
        """Generate optimization profiles for autotuning.

        Args:
            tuning_config (TuningConfig): Tuning configuration
            inputs (List[torch.Tensor]): List of input tensors

        Returns:
            List of OptimizationProfile objects representing different configurations

        Note:
            This method performs a cartesian product of all possible dimension
            combinations specified in dynamic_tensor_specs.
        """
        # every dimension created from the concrete input tensor shape
        # generate some dynamic dimension description based on the dynamic_tensors

        # Zero handles the case where a TRTLLM op has optional or scalar inputs.
        base_profile = OptimizationProfile(
            [
                (
                    [StaticDim(x) for x in t.size()]
                    if isinstance(t, torch.Tensor)
                    else [StaticDim(0)]
                )
                for t in inputs
            ],
            [None] * len(inputs),
        )

        for idx, initializer in tuning_config.tensor_initializers:
            base_profile.tensor_initializers[idx] = initializer

        generated_profiles: list[OptimizationProfile] = []

        dynamic_dims: list[tuple[Any, ...]] = []

        for spec in tuning_config.dynamic_tensor_specs:
            assert callable(spec.gen_tuning_buckets) or isinstance(
                spec.gen_tuning_buckets, (list, tuple)
            ), (
                "The given dynamic dimension must provide a opt value generation function or a list of opt values"
            )
            assert len(spec.input_idx) == len(spec.dim_idx), (
                f"The number of input indices and dimension indices must be the same, got {len(spec.input_idx)} and {len(spec.dim_idx)}"
            )

            if callable(spec.gen_tuning_buckets):
                opt_shapes = spec.gen_tuning_buckets(
                    _get_opt(base_profile.shapes[spec.input_idx[0]][spec.dim_idx[0]])
                )
            else:
                opt_shapes = spec.gen_tuning_buckets

            # Normalize candidate buckets to be monotonically non-decreasing and non-empty
            opt_shapes = tuple(sorted(set(opt_shapes)))
            assert len(opt_shapes) > 0, "Empty tuning buckets are not allowed"

            opt_shapes_max = {
                v1: v2
                for v1, v2 in zip(
                    opt_shapes, tuple(opt_shapes[1:]) + (float("inf"),), strict=True
                )
            }
            dynamic_dims.append(
                (spec.input_idx, spec.dim_idx, opt_shapes_max, opt_shapes)
            )

        # grid search, do cartesian product for all the dynamic axis
        dim_grids = itertools.product(*[d[-1] for d in dynamic_dims])
        for opt_point in dim_grids:
            p = copy.deepcopy(base_profile)
            for pos, (input_idx, dim_idx, opt_shapes_max, _opt_shapes) in enumerate(
                dynamic_dims
            ):
                opt_value = opt_point[pos]
                # TODO: fix me, how to set the min and max?
                min_value = opt_value
                max_value = opt_shapes_max[opt_value]
                for i in range(len(input_idx)):
                    p.shapes[input_idx[i]][dim_idx[i]] = DynamicDim(
                        min_value, opt_value, max_value
                    )

            # Adjust the profile to satisfy the constraints
            for constraint_spec in tuning_config.constraint_specs:
                min_value = opt_value = max_value = constraint_spec.infer_shape(
                    p.get_opt_shapes()
                )
                p.shapes[constraint_spec.input_idx][constraint_spec.dim_idx] = (
                    DynamicDim(min_value, opt_value, max_value)
                )
            generated_profiles.append(p)
            logger.debug(f"[Autotuner]: generated profile: {p}")
        return generated_profiles

    @classmethod
    def _find_nearest_profile(
        cls, shapes: tuple[tuple[int, ...], ...], tuning_config: TuningConfig
    ) -> tuple[tuple[int, ...], ...]:
        """Find the nearest optimization profile for given inputs
        User can define their own nearest profile generation method to reduce the host overhead.

        Args:
            shapes: Tuple of input tensor shapes
            tuning_config: Tuning configuration

        Return:
            Tuple: A tuple containing:
                - attributes: Tuple of runner attributes, sorted.
                - profile: Tuple of input tensor shapes
        """
        return cls._find_nearest_profile_cached(
            shapes,
            tuning_config.dynamic_tensor_specs,
            tuning_config.constraint_specs,
        )

    @classmethod
    @functools.lru_cache(maxsize=16384)
    def _find_nearest_profile_cached(
        cls,
        shapes: tuple[tuple[int, ...], ...],
        dynamic_tensor_specs: tuple[DynamicTensorSpec, ...],
        constraint_specs: tuple[ConstraintSpec, ...],
    ) -> tuple[tuple[int, ...], ...]:
        """Bucket-match ``shapes`` against the specs and constraints.

        The cache key excludes ``tensor_initializers`` because they do not affect
        profile selection. Equivalent configurations therefore share entries as
        long as their dynamic-spec callables are stable and hash-equivalent.
        """
        base_profile = list(list(shape) for shape in shapes)

        for spec in dynamic_tensor_specs:
            mapped_val = spec.map_to_tuning_buckets(
                base_profile[spec.input_idx[0]][spec.dim_idx[0]]
            )
            # Apply the same mapped bucket to all linked dimensions in this spec.
            for input_i, dim_i in zip(spec.input_idx, spec.dim_idx, strict=True):
                base_profile[input_i][dim_i] = mapped_val

        # associated dimensions dependent on other free dynamic dimensions, so assign -1 in the profile
        for constraint_spec in constraint_specs:
            base_profile[constraint_spec.input_idx][constraint_spec.dim_idx] = -1
        return tuple(tuple(shape) for shape in base_profile)

    @classmethod
    def _get_cache_key(
        cls,
        custom_op: str,
        runner: TunableRunner,
        input_shapes: tuple[tuple[int, ...], ...],
        tuning_config: TuningConfig,
        extras: tuple[Any, ...] = (),
        nearest_profile: tuple[tuple[int, ...], ...] | None = None,
    ) -> ProfilingCacheKey:
        if nearest_profile is None:
            nearest_profile = cls._find_nearest_profile(input_shapes, tuning_config)
        try:
            collective_ranks = runner.collective_ranks
        except AttributeError:
            collective_ranks = None
        return ProfilingCacheKey(
            custom_op=custom_op,
            runner_class_name=runner.__class__.__name__,
            runner_hash=hash(runner),
            nearest_profile=nearest_profile,
            extras=extras,
            collective_ranks=collective_ranks,
        )

    @staticmethod
    def _profiling_policy(tuning_config: TuningConfig) -> tuple:
        """Return measurement provenance that can change tactic ranking."""
        policy: tuple = (
            "cuda_graph_profile_replays",
            (
                int(tuning_config.cuda_graph_profile_replays)
                if tuning_config.use_cuda_graph
                else None
            ),
            "l2_cache_policy",
            tuning_config.l2_cache_policy,
        )
        # Preserve the existing provenance for all legacy callers. A tuning
        # request with a different timing objective must remeasure its tactics.
        if (
            tuning_config.use_cuda_graph
            and tuning_config.use_cuda_graph_individual_timing
            and not tuning_config.use_cold_l2_cache
        ):
            policy += ("cuda_graph_timing_mode", "individual")
        if autotune_max_candidates() is None:
            policy += ("candidate_search", "full")
        return policy

    @staticmethod
    def _default_profiling_policy(tuning_config: TuningConfig) -> tuple:
        """Policy assumed for cache entries created before provenance tracking."""
        return (
            "cuda_graph_profile_replays",
            1 if tuning_config.use_cuda_graph else None,
            # The legacy input-rotation implementation did not evict static
            # operands, so old persisted entries are treated as hot-L2.
            "l2_cache_policy",
            "hot",
        )

    def _create_tensor_like(
        self,
        origin_tensor: torch.Tensor,
        dims: list[Dim],
        initializer: TensorInitializer,
    ) -> torch.Tensor:
        """Create a new tensor matching the properties of the original tensor.

        Args:
            origin_tensor (torch.Tensor): Template tensor to match
            dims (List[Dim]): List of dimensions for the new tensor

        Returns:
            New tensor with specified dimensions and matching properties

        Note:
            Creates a zero tensor with the same dtype and device as the original,
            but with dimensions specified by the dims parameter.
        """
        dtype = origin_tensor.dtype
        device = origin_tensor.device
        shapes = tuple(_get_opt(d) for d in dims)
        return initializer(shapes, dtype, device)

    def _prepare_input_tensors(
        self, profile: OptimizationProfile, inputs: list[torch.Tensor | None]
    ) -> list[torch.Tensor | None]:
        """Create tensors matching *profile* shapes; reuse static inputs as-is."""
        default_initializer = autotuner_initializer_rand_scaled
        tensors: list[torch.Tensor | None] = []
        for i, p in enumerate(profile.shapes):
            if inputs[i] is None:
                # Some callers pass None for optional tensors (e.g. routing_logits
                # in non-routed MoE). Preserve None as-is.
                tensors.append(None)
            elif any(isinstance(d, DynamicDim) for d in p):
                tensor = self._create_tensor_like(
                    inputs[i],
                    p,
                    profile.tensor_initializers[i] or default_initializer,
                )
                tensors.append(tensor)
            else:
                tensors.append(inputs[i])
        return tensors

    def _has_stale_saved_winner(self, path: str) -> bool:
        """Check whether an unscoped save would replace a generation saved to this file."""
        abs_path = os.path.abspath(path)
        with self._lock:
            saved_generations = self._saved_tuned_generations.get(abs_path)
            if not saved_generations or not self.profiling_cache:
                return False
            cache = cast(_WinnerSourceDict, self.profiling_cache)
            # Only the final overlay for each portable key can advance its
            # owner's saved generation, even when several groups share it.
            latest_durable_by_file_key: dict[str, ProfilingCacheKey] = {}
            for cache_key, cache_value in self.profiling_cache.items():
                if self._provisional_winners.get(cache_key) is cache_value:
                    continue
                if self._blocklist.is_blocked(
                    cache_key.custom_op, cache_key.runner_class_name, cache_value[0]
                ):
                    continue
                latest_durable_by_file_key[cache_key.file_key] = cache_key
            for cache_key in latest_durable_by_file_key.values():
                owner = cache_key.collective_ranks, cache_key.file_key
                saved_gen = saved_generations.get(owner, 0)
                generation = cache._key_generations.get(cache_key, 0)
                if saved_gen > 0 and generation > 0 and generation != saved_gen:
                    return True
            return False

    def _save_configs_with_status(
        self, path: str, *, group: Optional["torch.distributed.ProcessGroup"] = None
    ) -> str | None:
        self._save_local.refusal = None
        try:
            self._save_configs(path, group=group)
            return self._save_local.refusal
        finally:
            self._save_local.refusal = None

    def save_configs(
        self, path: str, *, group: Optional["torch.distributed.ProcessGroup"] = None
    ) -> None:
        """Save the current profiling cache to a JSON file.

        .. deprecated:: 0.7.9
            Use :func:`flashinfer.autotune_v2`, whose managed store supports
            concurrent writers. Only one process at a time may write a v1
            cache file.

        Serializes all cached (runner, tactic) results so they can be loaded
        later via ``load_configs()`` or ``autotune(cache=...)``, avoiding the
        need to re-run autotuning.

        When configs were previously loaded via ``load_configs()``, those
        entries are included in the output as well (with in-memory profiling
        results taking priority for overlapping keys, except a winner already
        saved to this file, which yields to a different loaded entry). This
        ensures the saved file is always a complete, self-contained config. A
        loaded entry does
        not replace an entry another writer saved over it in this file since
        this process loaded it from there. Entries include their
        replay/L2 measurement policy when known, so tuning can reuse results
        measured under the same policy. Legacy entries without provenance are
        treated as hot-L2 measurements.

        If a file already exists at ``path``, its ``_metadata`` decides how
        the save proceeds:

            * matches the current environment (or the file predates
              metadata) — on-disk entries are merged with this process's
              entries and the original "created by" record is preserved;
            * indeterminate (``"unknown"`` values, or keys missing from
              files written by older flashinfer versions) — the on-disk
              entries were tuned in an environment the writer could not
              identify, so the file is **replaced** with this process's
              configs stamped with the current metadata (healing the file);
            * definite conflict — the file belongs to a different
              environment sharing this path; the save is skipped with a
              warning so that environment's configs survive.

        Note:
            This is called automatically on exit from
            ``with autotune(True, cache=path):``. Direct calls are only needed
            for advanced use cases.

        Args:
            path: File path to write the JSON config to.
            group: Export process-wide entries plus this group's loads and
                winners. Omit to include all groups. Later-registered groups
                override earlier loads on matching portable keys. In-memory
                winners overlay loaded records in write order, subject to
                the disk merge rules above. Only unscoped saves publish
                process-wide product namespaces. If replacing an existing
                cache would discard namespaced product records, a group-scoped
                save warns and leaves the file untouched.

        Example::

            # Preferred: use autotune(cache=...) for automatic save/load
            with autotune(True, cache="/path/to/config.json"):
                model(inputs)

            # Advanced: manual save after tuning
            with autotune(True):
                model(inputs)
            AutoTuner.get().save_configs("/path/to/config.json")
        """
        _warn_v1_cache_file("AutoTuner.save_configs()")
        self._save_configs(path, group=group)

    def _save_configs(
        self, path: str, *, group: Optional["torch.distributed.ProcessGroup"] = None
    ) -> None:
        """:meth:`save_configs` for FlashInfer's own callers, no warning."""
        ranks = _collective_ranks(group)
        self._save_local.refusal = None
        # Protocol callbacks already hold this RLock. Use it for the entire
        # read/merge/replace and acknowledgment to avoid a second lock order.
        with self._lock:
            obs_path = _cache_observation_path(path)
            seq_at_snapshot = self._dirty_seq
            configs: dict[str, Any] = {}
            # Workspace saves merge the destination's own product records.
            # Only a process-wide save can consume pending namespace writes.
            namespaced_records = (
                copy.deepcopy(self._namespaced_records) if ranks is None else {}
            )
            dirty_namespaces = (
                frozenset(self._dirty_namespaces) if ranks is None else frozenset()
            )
            invalidated_file_keys = frozenset(self._invalidated_file_keys)
            abs_path = os.path.abspath(path)
            ns_epoch_at_snapshot = self._namespaced_records_epoch
            snapshot_namespace_keys = frozenset(self._namespaced_records)
            has_observed = obs_path in self._observed_cache_generations
            observed = self._observed_cache_generations.get(obs_path)
            has_loaded_namespaces = obs_path in self._unobserved_cache_namespaces
            unobserved = self._unobserved_cache_namespaces.get(obs_path)
            # Compare each owner with its last successful save to this file.
            saved_generations = self._saved_tuned_generations.get(abs_path, {})
            entry_source_ranks: dict[str, tuple[int, ...] | None] = {}
            blocklisted_file_keys = frozenset(self._blocklisted_file_keys)

            # Overlay group loads in registration order before measured winners.
            groups = (
                self._group_file_configs.items()
                if ranks is None
                else ((ranks, self._group_file_configs.get(ranks, {})),)
            )
            for src_ranks, table in ((None, self._file_configs), *groups):
                rejected = self._rejected_keys(
                    None, ranks if src_ranks is None else src_ranks
                )
                blocked = set(self._blocklisted_keys_in(table, table))
                for file_key in table:
                    if file_key in rejected or file_key in blocked:
                        continue
                    runner_name, tactic, policy, selection = self._file_record(
                        file_key, src_ranks
                    )
                    configs[file_key] = [runner_name, _tactic_to_json(tactic)]
                    entry_source_ranks[file_key] = src_ranks
                    if policy is not None:
                        configs[file_key].append(policy)
                        if selection is not None:
                            configs[file_key].append(selection)
            num_previous = len(configs)
            # Keys that were loaded before the overlay below; aliases inserted
            # by earlier iterations of the loop must not count as loaded.
            loaded_file_keys = frozenset(configs)
            # Tuned winners that replace a loaded entry in this save, as
            # (runner, tactic, policy, selection) for _file_configs below.
            retuned_loaded: dict[str, tuple[str, Any, Any, Any]] = {}
            # Groups can share a portable key. Only the final overlay's owner
            # can advance its saved generation for this file.
            written_unsaved: dict[str, tuple[tuple, int]] = {}

            # Overlay in-memory profiling results: unsaved results take priority
            # over loaded configs; already-saved results fill missing keys without
            # clobbering fresher loaded entries or re-writing blocklisted tactics.
            # A scoped save can omit an owner, and a later overlay can shadow
            # one even when both owners are in scope.
            unsaved_owners: dict[tuple, int] = {}
            overlaid: set[str] = set()
            cache = cast(_WinnerSourceDict, self.profiling_cache)
            latest_durable_by_owner: dict[tuple, ProfilingCacheKey] = {}
            for cache_key, cache_value in self.profiling_cache.items():
                if self._provisional_winners.get(cache_key) is cache_value:
                    continue
                if self._blocklist.is_blocked(
                    cache_key.custom_op, cache_key.runner_class_name, cache_value[0]
                ):
                    continue
                latest_durable_by_owner[
                    (cache_key.collective_ranks, cache_key.file_key)
                ] = cache_key
            for cache_key, cache_value in self.profiling_cache.items():
                file_key = cache_key.file_key
                owner = cache_key.collective_ranks, file_key
                in_scope = ranks is None or cache_key.collective_ranks in (
                    None,
                    ranks,
                )
                tactic, _ = cache_value
                provisional = self._provisional_winners.get(cache_key) is cache_value
                if provisional or self._blocklist.is_blocked(
                    cache_key.custom_op, cache_key.runner_class_name, tactic
                ):
                    # A stale load must not replace this owner's last save.
                    # A sibling group's load is still eligible for the merge.
                    if (
                        in_scope
                        and file_key not in overlaid
                        and owner not in latest_durable_by_owner
                        and saved_generations.get(owner, 0) > 0
                        and entry_source_ranks.get(file_key)
                        in (None, cache_key.collective_ranks)
                    ):
                        configs.pop(file_key, None)
                        entry_source_ranks.pop(file_key, None)
                    continue
                if latest_durable_by_owner.get(owner) != cache_key:
                    continue
                generation = cache._key_generations.get(cache_key, 0)
                if not in_scope:
                    if generation > 0:
                        unsaved_owners[owner] = generation
                    continue
                # Blocking a newer alias can make an older generation active again.
                is_unsaved = generation > 0 and generation != saved_generations.get(
                    owner, 0
                )
                if is_unsaved:
                    unsaved_owners[owner] = generation

                # Store runner class name (not positional index) for robustness
                tactic_json = _tactic_to_json(tactic)
                entry = [cache_key.runner_class_name, tactic_json]
                policy = self._profiling_cache_policies.get((None, cache_key))
                selection = None
                if policy is not None:
                    entry.append(policy)
                    # How the winner was chosen follows its policy, so that
                    # loaders reading only [runner, tactic, policy] still work.
                    selection = self._profiling_cache_selections.get((None, cache_key))
                    if selection is not None:
                        entry.append(selection)
                # An already-saved winner yields to a loaded entry unless this
                # file last held that very winner (what it received from this
                # process's own save): an entry loaded from another file must
                # not replace it.
                if (
                    not is_unsaved
                    and file_key in loaded_file_keys
                    and json.loads(json.dumps(entry))
                    != self._loaded_entries_for(
                        abs_path, cache_key.collective_ranks
                    ).get(file_key)
                ):
                    continue
                configs[file_key] = entry
                entry_source_ranks[file_key] = cache_key.collective_ranks
                overlaid.add(file_key)
                if is_unsaved:
                    written_unsaved[file_key] = (owner, generation)
                else:
                    written_unsaved.pop(file_key, None)
                if (
                    is_unsaved
                    and file_key in loaded_file_keys
                    and cache_key.collective_ranks is None
                ):
                    retuned_loaded[file_key] = (
                        cache_key.runner_class_name,
                        tactic,
                        policy,
                        selection,
                    )
                else:
                    retuned_loaded.pop(file_key, None)

            # Snapshot the final overlay's baseline before merging disk entries.
            loaded_here = {
                file_key: self._loaded_entries_for(abs_path, src_ranks).get(file_key)
                for file_key, src_ranks in entry_source_ranks.items()
            }

            current_meta = _collect_metadata()

            # Re-read the file from disk and merge to reduce lost updates when
            # multiple processes save to the same path.  Entries from this
            # process take priority over on-disk entries, except an entry it
            # loaded from this file that another writer has since replaced
            # there.  The decision is made
            # here, at save time, so that a file healed or replaced by another
            # process since our load_configs() call is re-evaluated against its
            # current on-disk metadata.
            original_metadata = None
            disk_generation: str | None = None
            disk_record_keys: set[str] = set()
            disk_records_malformed = False
            replace_disk = True
            written_entries: dict[str, Any] = dict(configs)
            try:
                with open(abs_path, "r") as f:
                    disk_configs = json.load(f)
                if not isinstance(disk_configs, dict):
                    disk_configs = {}
                disk_meta = disk_configs.pop(_METADATA_KEY, None)
                disk_generation = disk_configs.pop(_CACHE_GENERATION_KEY, None)
                disk_namespaced_records = disk_configs.pop(_NAMESPACED_RECORDS_KEY, {})
                disk_records_malformed = not isinstance(disk_namespaced_records, dict)
                if not disk_records_malformed:
                    disk_record_keys = set(disk_namespaced_records)
                hard, soft = (
                    _classify_metadata_mismatches(disk_meta, current_meta)
                    if disk_meta is not None
                    else ({}, {})
                )
                is_upgrade = bool(hard) and _is_software_upgrade(hard)
                replace_disk = is_upgrade or (bool(soft) and not hard)
                if dirty_namespaces:
                    if disk_generation != observed:
                        raise RuntimeError(
                            "Autotuner cache changed after it was loaded; namespaced "
                            "records require one writer per cache path"
                        )
                    blocked = (
                        set()
                        if has_observed and replace_disk
                        else (unobserved if has_loaded_namespaces else disk_record_keys)
                    )
                    if (
                        blocked is None
                        or not dirty_namespaces.isdisjoint(blocked)
                        or (
                            disk_records_malformed
                            and not (has_observed and replace_disk)
                        )
                    ):
                        raise RuntimeError(
                            "Autotuner cache already contains namespaced records that "
                            "were not loaded; load the cache before publishing "
                            "namespaced records"
                        )
                if hard and not is_upgrade:
                    # Genuine environment conflict: leave the other
                    # environment's file untouched (mirrors load_configs).
                    detail = (
                        f"the file was created in a different environment "
                        f"({_format_meta_mismatches(hard)}). Use a different "
                        f"cache path for the current environment, or delete "
                        f"the file to re-prime it."
                    )
                    message = f"[Autotuner]: Not saving configs to {path}: {detail}"
                    if "hard" in self._warned_cache_mismatch:
                        logger.debug(message)
                    else:
                        self._warned_cache_mismatch.add("hard")
                        logger.warning(message)
                    self._save_local.refusal = detail
                    return
                if (
                    ranks is not None
                    and replace_disk
                    and (disk_record_keys or disk_records_malformed)
                ):
                    detail = (
                        f"a group-scoped save cannot replace a cache file containing "
                        f"namespaced product records "
                        f"({_format_meta_mismatches({**hard, **soft})}). "
                        f"Save without a group after verifying product records, or "
                        f"use a separate workspace cache path."
                    )
                    message = f"[Autotuner]: Not saving configs to {path}: {detail}"
                    if "scoped_records" in self._warned_cache_mismatch:
                        logger.debug(message)
                    else:
                        self._warned_cache_mismatch.add("scoped_records")
                        logger.warning(message)
                    self._save_local.refusal = detail
                    return
                if not replace_disk:
                    # Same environment: merge on-disk entries and preserve the
                    # original "created by" record.
                    for file_key in invalidated_file_keys:
                        disk_configs.pop(file_key, None)
                    # An entry dropped at load time because its tactic is
                    # blocklisted is removed only while the on-disk tactic is
                    # still blocklisted: another writer may have re-tuned the
                    # key to a permitted tactic since, and that result must
                    # survive this save.
                    stale: dict[str, tuple[str, Any]] = {}
                    for file_key in blocklisted_file_keys:
                        value = disk_configs.get(file_key)
                        if isinstance(value, list) and len(value) >= 2:
                            stale[file_key] = (value[0], _json_to_tactic(value[1]))
                    for file_key in self._blocklisted_keys_in(stale, stale):
                        disk_configs.pop(file_key, None)
                    written_entries = {}
                    for file_key, value in configs.items():
                        # Another writer saved this key here since this process
                        # loaded or last saved it in this file: keep that entry.
                        seen = loaded_here.get(file_key)
                        if (
                            file_key not in written_unsaved
                            and seen is not None
                            and disk_configs.get(file_key, seen) != seen
                        ):
                            continue
                        disk_configs[file_key] = value
                        written_entries[file_key] = value
                    configs = disk_configs
                    original_metadata = disk_meta
                    if isinstance(disk_namespaced_records, dict):
                        # Changed namespaces replace the file's; the others only
                        # fill a namespace the file lacks, so another writer's
                        # update is kept.
                        for ns, records in namespaced_records.items():
                            if ns in dirty_namespaces:
                                disk_namespaced_records[ns] = records
                            else:
                                disk_namespaced_records.setdefault(ns, records)
                    # A tactic-only export must preserve even malformed records.
                    namespaced_records = disk_namespaced_records
                # Replace entries from before a software upgrade or from an
                # indeterminate environment, stamping the current metadata.
            except FileNotFoundError:
                if dirty_namespaces and observed is not None:
                    raise RuntimeError(
                        "Autotuner cache disappeared after it was loaded; namespaced "
                        "records require one writer per cache path"
                    ) from None
            except json.JSONDecodeError:
                if dirty_namespaces:
                    raise RuntimeError(
                        "Autotuner cache became invalid JSON after it was loaded; "
                        "namespaced records require one writer per cache path"
                    ) from None

            # Compute after disk merge so the count reflects the actual file delta.
            num_new = len(configs) - num_previous

            # Place metadata first in the output for readability.
            ordered = {}
            ordered[_METADATA_KEY] = original_metadata or current_meta
            if namespaced_records or (disk_records_malformed and not replace_disk):
                ordered[_NAMESPACED_RECORDS_KEY] = namespaced_records
            for k in sorted(configs):
                ordered[k] = configs[k]

            generation_source = json.dumps(
                ordered, sort_keys=True, separators=(",", ":")
            ).encode()
            new_generation = hashlib.sha256(generation_source).hexdigest()
            ordered[_CACHE_GENERATION_KEY] = new_generation
            normalized_written = json.loads(json.dumps(written_entries))

            # Atomic write: write to a temp file then replace the target.
            # This prevents readers from seeing a partially-written file and
            # guards against data loss if the process is killed mid-write.
            # The temp file is created in the same directory (dir=dir_name) so
            # that os.replace() is a same-filesystem rename, which is atomic.
            dir_name = os.path.dirname(abs_path)
            if dir_name:
                os.makedirs(dir_name, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(
                dir=dir_name, suffix=".tmp", prefix=".autotuner_"
            )
            fd_owned = True
            try:
                with os.fdopen(fd, "w") as f:
                    fd_owned = False
                    json.dump(ordered, f, indent=2)
                os.replace(tmp_path, abs_path)
            except BaseException:
                if fd_owned:
                    with contextlib.suppress(OSError):
                        os.close(fd)
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)
                raise

            for file_key, value in normalized_written.items():
                saved_here = self._loaded_entries_for(
                    abs_path, entry_source_ranks[file_key], create=True
                )
                saved_here[file_key] = value
            # This file now holds these winners; other files still need them.
            # A winner skipped as blocklisted was not written: it stays unsaved.
            self._saved_tuned_generations.setdefault(abs_path, {}).update(
                {
                    owner: generation
                    for file_key, (owner, generation) in written_unsaved.items()
                    if file_key in written_entries
                }
            )
            # A loaded entry that this save replaced with a tuned winner is
            # superseded: later saves (to any file) must not write it back.
            for file_key, (
                runner_name,
                tactic,
                policy,
                selection,
            ) in retuned_loaded.items():
                if (
                    file_key not in written_entries
                    or file_key not in self._file_configs
                ):
                    continue
                self._file_configs[file_key] = (runner_name, tactic)
                self._file_config_policies.pop(file_key, None)
                self._file_config_selections.pop(file_key, None)
                if policy is not None:
                    self._file_config_policies[file_key] = tuple(policy)
                    if selection is not None:
                        self._file_config_selections[file_key] = dict(selection)
            # Only clear dirty if no new results arrived during the save and
            # every persistable winner has reached at least one file.
            if self._dirty_seq == seq_at_snapshot:
                self._dirty_namespaces.difference_update(dirty_namespaces)
                if not self._dirty_namespaces and all(
                    any(
                        saved.get(owner, 0) == generation
                        for saved in self._saved_tuned_generations.values()
                    )
                    for owner, generation in unsaved_owners.items()
                ):
                    self._dirty = False
            # Scoped exports only advance a matching baseline. Never restore
            # observations invalidated by a concurrent load or clear.
            matched = has_observed and observed == disk_generation
            if self._namespaced_records_epoch == ns_epoch_at_snapshot and (
                ranks is None or matched
            ):
                self._observed_cache_generations[obs_path] = new_generation
                if replace_disk:
                    unobserved = set()
                elif disk_records_malformed:
                    unobserved = None
                elif not (matched and has_loaded_namespaces):
                    unobserved = disk_record_keys - dirty_namespaces
                elif unobserved is not None:
                    # Legacy files have no generation to flag added namespaces.
                    if disk_generation is None:
                        unobserved = unobserved | (
                            disk_record_keys - snapshot_namespace_keys
                        )
                    unobserved = unobserved - dirty_namespaces
                self._unobserved_cache_namespaces[obs_path] = unobserved

        logger.info(
            f"[Autotuner]: Saved {len(configs)} configs to {path} "
            f"({num_new} new, {num_previous} from previous config)"
        )

    def load_configs(
        self, path: str, *, group: Optional["torch.distributed.ProcessGroup"] = None
    ) -> bool:
        """Load autotuner configs from a JSON file.

        Populates the internal config lookup table so that ``search_cache()``
        can return pre-tuned results without re-running autotuning.

        If the file contains ``_metadata`` that does not match the current
        environment, the entire cache is **skipped** to avoid silently
        using invalid tactics.  Specifically the following metadata fields
        must all match (or be the wildcard ``"*"``):

            * ``flashinfer_version`` (writer bucketing/ordering changes)
            * ``cuda_version``
            * ``cublas_version``
            * ``cudnn_version`` (backend)
            * ``cudnn_frontend_version`` (Python wrapper -- can shuffle
              ``policy=ALL`` plan_index ordering independent of backend)
            * ``gpu`` (different SM may expose different engines)

        A skipped cache is handled in one of two ways by the next
        :meth:`save_configs` on the same path:

            * the saved metadata records only **older** software versions
              on the same GPU (an upgrade) — the file is replaced with
              freshly tuned configs, as for an indeterminate file below;
            * the saved metadata records any other **definite** conflicting
              value — a genuine environment conflict; the file is never
              overwritten.  Use a different cache path, or delete the file
              to re-prime it for this environment.
            * the saved metadata is **indeterminate** — ``"unknown"``
              values (the writer could not detect e.g. its cuDNN version),
              or keys missing entirely from files written by older
              flashinfer versions.  The file is replaced with freshly
              tuned configs and the current environment's metadata, so the
              cache heals instead of being re-tuned forever.

        See :func:`_collect_metadata` for the exact field list.

        Note:
            This is called automatically on entry to
            ``with autotune(cache=path):``. Direct calls are only needed
            for advanced use cases.

        Args:
            path: File path to the JSON config file (produced by
                ``save_configs()``).
            group: Limit replay and invalidation to this collective's members.
                Only process-wide loads (group omitted) replace product
                namespaces. A scoped ``save_configs`` exports
                only process-wide entries and that group's entries. Unscoped
                saves overlay group loads in registration order (last wins),
                then in-memory winners.

        Returns:
            True if configs were loaded successfully, False if the cache was
            skipped due to an environment mismatch.

        Raises:
            FileNotFoundError: If the config file does not exist.
            json.JSONDecodeError: If the file is not valid JSON.

        Example::

            # Preferred: use autotune(cache=...) for automatic save/load
            with autotune(False, cache="/path/to/config.json"):
                model(inputs)

            # Advanced: manual load
            AutoTuner.get().load_configs("/path/to/config.json")
        """
        ranks = _collective_ranks(group)
        with self._lock:
            try:
                return self._load_configs(path, ranks)
            finally:
                # Even an ignored file can be accepted on a peer. Both ranks must
                # invalidate hot collective answers before the next lookup.
                self._invalidate_served_configs(ranks)

    def _load_configs(self, path: str, ranks: tuple[int, ...] | None) -> bool:
        with open(path, "r") as f:
            configs = json.load(f)

        # Remove metadata keys so they don't end up in _file_configs.
        saved_meta = configs.pop(_METADATA_KEY, None)
        saved_generation = configs.pop(_CACHE_GENERATION_KEY, None)
        namespaced_records = configs.pop(_NAMESPACED_RECORDS_KEY, {})

        # If the cache was created in a different environment, skip it
        # entirely to avoid silently using invalid or suboptimal tactics.
        if saved_meta is not None:
            current_meta = _collect_metadata()
            hard, soft = _classify_metadata_mismatches(saved_meta, current_meta)
            if hard or soft:
                if hard and _is_software_upgrade(hard):
                    severity = "upgrade"
                    consequence = (
                        "Tactics are not portable across these versions; "
                        "operations are tuned again and the next save "
                        "replaces the file for the current environment."
                    )
                elif hard:
                    severity = "hard"
                    consequence = (
                        "Results will not be saved to this file to avoid "
                        "overwriting configs from a different environment, "
                        "so every run tunes these operations again. Use a "
                        "different cache path for the current environment, "
                        "or delete the file to re-prime it."
                    )
                else:
                    severity = "soft"
                    consequence = (
                        "The file's recorded environment is indeterminate, "
                        "so the next save will replace it with freshly "
                        "tuned configs for the current environment."
                    )
                message = (
                    f"[Autotuner]: Cache file {path} was created in a "
                    f"different environment "
                    f"({_format_meta_mismatches({**hard, **soft})}). "
                    f"Ignoring all {len(configs)} cached configs. {consequence}"
                )
                with self._lock:
                    if ranks is None:
                        self._reset_namespaced_records()
                        self._observe_cache_generation(path, saved_generation)
                    if severity in self._warned_cache_mismatch:
                        logger.debug(message)
                    else:
                        self._warned_cache_mismatch.add(severity)
                        logger.warning(message)
                return False

        if ranks is None and not isinstance(namespaced_records, dict):
            raise ValueError("Autotuner namespaced records must be a JSON object")
        parsed_entries, skipped_legacy_cudnn_tactics = _parse_saved_config_entries(
            configs
        )
        loaded_keys: list[str] = []
        with self._lock:
            loaded_here = self._loaded_entries_for(
                os.path.abspath(path), ranks, create=True
            )
            if ranks is None:
                self._reset_namespaced_records()
                self._namespaced_records = copy.deepcopy(namespaced_records)
                self._observe_cache_generation(path, saved_generation)
            entries: dict[str, tuple] = (
                self._file_configs
                if ranks is None
                else self._group_file_configs.setdefault(ranks, _WinnerSourceDict())
            )
            rejected_file_keys = self._rejected_keys(None, ranks)
            for key, (runner_name, tactic, value) in parsed_entries.items():
                if key in self._invalidated_file_keys or key in rejected_file_keys:
                    continue
                loaded_here[key] = value
                loaded_keys.append(key)
                policy = tuple(value[2]) if len(value) > 2 else None
                selection = (
                    value[3] if len(value) > 3 and isinstance(value[3], dict) else None
                )
                self._blocklisted_file_keys.discard(key)
                if ranks is not None:
                    entries[key] = (runner_name, tactic, policy, selection)
                    continue
                # A later process-wide load supersedes matching group entries.
                for group_entries in self._group_file_configs.values():
                    group_entries.pop(key, None)
                self._file_configs[key] = (runner_name, tactic)
                # Older records contain only runner and tactic. Do not inherit
                # provenance from a previously loaded record for the same key.
                self._file_config_policies.pop(key, None)
                self._file_config_selections.pop(key, None)
                if policy is not None:
                    self._file_config_policies[key] = policy
                if selection is not None:
                    self._file_config_selections[key] = dict(selection)
            earlier_keys = entries.keys() - set(loaded_keys)

        if skipped_legacy_cudnn_tactics:
            logger.warning(
                f"[Autotuner]: Skipped {skipped_legacy_cudnn_tactics} legacy "
                "cuDNN config(s) using integer plan-index tactics. They will "
                "be re-tuned when autotuning is enabled."
            )
        # Only this file's entries count against (and are attributed to) it.
        dropped_blocklisted = self._drop_blocklisted_file_configs(
            path, loaded_keys, ranks
        )
        # A blocklist loaded after an earlier cache file retires that file's
        # listed entries here too, reported under their own source.
        self._drop_blocklisted_file_configs(
            "previously loaded cache files", earlier_keys, ranks
        )

        logger.info(
            f"[Autotuner]: Loaded "
            f"{len(loaded_keys) - dropped_blocklisted} "
            f"configs from {path}"
        )
        return True

    def _reset_namespaced_records(self, *, clear_observations: bool = False) -> None:
        """Drop active records (and optionally file baselines) under the tuner lock."""
        self._namespaced_records.clear()
        self._dirty_namespaces.clear()
        if clear_observations:
            self._observed_cache_generations.clear()
        self._unobserved_cache_namespaces.clear()
        self._namespaced_records_epoch += 1

    def _observe_cache_generation(self, path: str, generation: str | None) -> None:
        """Record the cache generation seen before a single-writer update."""
        obs_path = _cache_observation_path(path)
        with self._lock:
            self._observed_cache_generations[obs_path] = generation
            self._unobserved_cache_namespaces[obs_path] = set()

    def _protocol_records_for_namespace(self, namespace: str) -> dict[str, Any]:
        _protocol_cache_key(namespace, "")
        store = self._active_managed_store
        if store is not None:
            _hydrate_from_store(self, store)
        identity = self._winner_cache_identity() or ("__memory__",)
        return self._protocol_record_partitions.setdefault(identity, {}).setdefault(
            namespace, {}
        )

    def get_protocol_records(self, namespace: str) -> dict[str, Any]:
        """Read protocol records under the active persistence identity."""
        with self._lock:
            return copy.deepcopy(self._protocol_records_for_namespace(namespace))

    def get_protocol_record(self, namespace: str, key: str) -> Any:
        """Look up one record without copying the entire namespace."""
        fields = _protocol_cache_key(namespace, key)
        with self._lock:
            records = self._protocol_records_for_namespace(namespace)
            store = self._active_managed_store
            if key not in records and store is not None:
                entry = store.lookup(str(fields))
                if entry is not None and entry.runner == namespace:
                    records[key] = entry.tactic
            return copy.deepcopy(records.get(key))

    def publish_protocol_record(
        self, namespace: str, key: str, value: Any, *, persist: bool
    ) -> None:
        """Publish a JSON result through the ordinary managed-entry writer."""
        fields = _protocol_cache_key(namespace, key)
        # Keep memory and disk results in the same JSON representation. Unlike
        # runner tactics, protocol payloads do not require hashable tuples.
        value = json.loads(json.dumps(value, allow_nan=False))
        with self._lock:
            records = self._protocol_records_for_namespace(namespace)
            records[key] = value
            store = self._active_managed_store
            if store is not None and persist:
                store.publish(str(fields), namespace, value, key_fields=fields)

    def get_namespaced_records(self, namespace: str) -> dict[str, Any]:
        """Return a copy of product-owned records loaded for one namespace."""
        if not namespace or namespace.startswith("_"):
            raise ValueError("namespace must be a nonempty public identifier")
        with self._lock:
            return copy.deepcopy(self._namespaced_records.get(namespace, {}))

    def publish_namespaced_records(
        self, namespace: str, records: dict[str, Any]
    ) -> None:
        """Replace one product namespace and mark the shared cache dirty."""
        if not namespace or namespace.startswith("_"):
            raise ValueError("namespace must be a nonempty public identifier")
        if not isinstance(records, dict):
            raise TypeError("namespaced records must be a dictionary")
        # Validate the transport boundary now, before an autotune context exits.
        json.dumps(records, sort_keys=True, separators=(",", ":"))
        with self._lock:
            self._namespaced_records[namespace] = copy.deepcopy(records)
            self._dirty_namespaces.add(namespace)
            self._dirty = True
            self._dirty_seq += 1

    def _prepare_input_tensors_with_batches(
        self,
        inputs: list[Any],
        tuning_config: TuningConfig,
    ) -> list[list[Any]]:
        """Prepare arena schedules or reuse inputs for explicitly flushed profiling."""
        if not tuning_config.use_cold_l2_cache:
            return [inputs]

        schedule_length = (
            tuning_config.cold_chain_launches
            if tuning_config.uses_cold_chain
            else self._get_profiling_repeat(tuning_config)
        )

        arena_indices = (
            tuning_config.profile_arena_input_indices
            or tuning_config.value_aware_input_indices
        )
        if arena_indices:
            if not set(tuning_config.value_aware_input_indices).issubset(arena_indices):
                raise ValueError(
                    "value-aware inputs must be assigned to the profile arena "
                    "when cold-L2 profiling is enabled"
                )
            l2_cache_size_bytes = self._get_l2_cache_size_in_bytes()
            lane_payload_bytes = 0
            for input_index in arena_indices:
                if input_index < 0 or input_index >= len(inputs):
                    raise IndexError(
                        f"profile-arena input index {input_index} is invalid"
                    )
                tensor = inputs[input_index]
                if not isinstance(tensor, torch.Tensor):
                    raise TypeError(
                        f"profile-arena input {input_index} must be a torch.Tensor"
                    )
                lane_payload_bytes = ValueProfileArena._align(lane_payload_bytes)
                lane_payload_bytes += ValueProfileArena.span_bytes(tensor)
            lane_payload_bytes = ValueProfileArena._align(lane_payload_bytes)
            target_working_set_bytes = (
                2 * l2_cache_size_bytes + ValueProfileArena._ALIGNMENT_BYTES
            )
            if (
                tuning_config.uses_cold_chain
                and not tuning_config.value_aware_input_indices
            ):
                touched_bytes = sum(
                    inputs[i].numel() * inputs[i].element_size() for i in arena_indices
                )
                if touched_bytes > target_working_set_bytes:
                    # Already streamed from DRAM each launch; no copy needed.
                    return [inputs] * schedule_length
                if lane_payload_bytes > target_working_set_bytes:
                    # A small gapped tensor whose span is too large to copy
                    # into distinct lanes: time single cold launches instead.
                    return [inputs]
            # Each lane is visited once in both the A and B arenas, so a
            # schedule can reach at most length // 2 lanes per arena. Do not
            # allocate lanes that the timed replay cannot touch.
            reachable_ring_lanes = max(schedule_length // 2, 1)
            num_ring_lanes = min(
                reachable_ring_lanes,
                max(
                    1,
                    (target_working_set_bytes + lane_payload_bytes - 1)
                    // lane_payload_bytes,
                ),
            )
            arena = ValueProfileArena(
                inputs,
                arena_indices,
                num_ring_lanes=num_ring_lanes,
                l2_cache_size_bytes=l2_cache_size_bytes,
            )
            # Keep the full measurement schedule while cycling through only
            # enough physical lanes to evict L2. Profiling precision therefore
            # does not multiply the arena's state/cache allocation.
            batches = arena.iteration_inputs(schedule_length)
            logger.debug(
                "[Autotuner] profile-arena cold-L2 profiling uses two "
                f"{arena.arena_size_bytes}-byte arenas, {num_ring_lanes} physical "
                f"lanes, and {len(batches)} scheduled iterations"
            )
            return batches

        # Each measured invocation already follows an explicit L2 flush. Reuse
        # the original tensors so profiling preserves strides, pointer alignment,
        # and aliases (including nested split views). Tensor.clone() can compact
        # gapped views and would measure a different layout from the caller's.
        return [inputs]

    def _get_profiling_repeat(self, tuning_config: TuningConfig) -> int:
        profiling_repeat = tuning_config.profiling_repeat
        if profiling_repeat is None:
            profiling_repeat = self.repeat
        if profiling_repeat <= 0:
            raise ValueError("profiling_repeat must be positive")
        return profiling_repeat

    def clear_cache(self) -> None:
        """Clear the profiling cache and user-loaded file configs."""
        with self._lock:
            self.profiling_cache.clear()
            self._ranked_tactics_cache.clear()
            self._ranked_tactics_partitions.clear()
            self._profiling_cache_policies.clear()
            self._profiling_cache_selections.clear()
            self._profiling_cache_candidates.clear()
            self._file_configs.clear()
            self._group_file_configs.clear()
            self._loaded_file_entries.clear()
            self._group_loaded_file_entries.clear()
            self._tuned_file_key_generations.clear()
            self._saved_tuned_generations.clear()
            self._file_config_policies.clear()
            self._file_config_selections.clear()
            self._invalidated_file_keys.clear()
            self._blocklisted_file_keys.clear()
            self._excluded_file_keys.clear()
            self._group_excluded_file_keys.clear()
            self._rejected_file_keys.clear()
            self._group_rejected_file_keys.clear()
            self._provisional_winners.clear()
            self._partition_provisional_winners.clear()
            self._alias_key_consumers.clear()
            self._runner_alias_keys.clear()
            self._stale_runner_alias_refs.clear()
            self._reset_namespaced_records(clear_observations=True)
            self._logged_file_hits.clear()
            self._logged_cache_miss_oor.clear()
            self._tune_data_memo.clear()
            self._dirty = False
            self._dirty_seq = 0
            self._winner_partitions.clear()
            self._protocol_record_partitions.clear()
            self._protocol_cache_generation += 1
            self._cache_epoch += 1
            self._served_epochs.clear()
            self._managed_decoded.clear()
            # Forget the hydration markers too, or the next attach would
            # skip its bulk preload and every cleared key would pay a lazy
            # disk read instead.
            self._preloaded_stores.clear()
            # Forget the per-identity disk memos on every registered store so
            # cleared keys re-probe disk (the explicit invalidation point).
            for store in self._managed_stores.values():
                store.clear_memo()

    def reset_statistics(self) -> None:
        """Reset all statistics counters."""
        self.stats = AutoTunerStatistics()

    def _get_l2_cache_size_in_bytes(self, device_id: int | None = None) -> int:
        """Return the L2 cache size in bytes for the given (or current) CUDA device."""
        if device_id is None:
            device_id = torch.cuda.current_device()
        return torch.cuda.get_device_properties(device_id).L2_cache_size
