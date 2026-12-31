"""Managed on-disk autotune cache (v2, experimental).

Design doc: ``docs/design_docs/autotuner_v2.md`` — read it before changing the
store layout, the environment identity, or the attach semantics, and update it
in the same PR if this file's behavior changes.

This module owns managed persistence and its context controls. Given a canonical lookup key
(the same ``str((custom_op, runner_class_name, profile, extras))`` string the
:class:`~flashinfer.autotuner.AutoTuner` uses for its JSON config files), it
stores one winner per key as one small JSON file under an
environment-hashed directory:

.. code-block:: text

    <root>/v2/<environment_hash>/
        manifest.json               # canonical environment, human-readable
        entries/<operation_hash>.json
        locks/<operation_hash>.lock   # writers of that entry take turns

Design rules (kept deliberately minimal for the first version):

* The environment hash isolates incompatible environments (FlashInfer,
  CUDA, cuBLAS, cuDNN backend/frontend versions, GPU). A version bump
  simply produces a new directory; old directories are left untouched.
* One entry file per tuned operation, published with a same-directory
  temporary file + atomic ``os.replace``. Concurrent writers may do
  redundant work; the last valid atomic write wins. Writers of one entry
  (publish and discard) hold its ``flock`` lock only around the file
  operation, never while tuning; readers never lock.
* A missing, malformed, or key-mismatched entry is a cache miss, never an
  error. Cache failures must not affect correctness.
* This module does not interpret tactics. Callers pass JSON-safe tactic
  values in and get them back out unchanged
  (see ``flashinfer.autotuner._tactic_to_json`` / ``_json_to_tactic``).

The cache root defaults to ``FLASHINFER_CACHE_DIR/autotune`` and can be
overridden with the ``FLASHINFER_AUTOTUNE_CACHE_DIR`` environment variable
or ``autotune_v2(cache_root=...)`` (always a directory, never a schema-bearing
filename: the location is placement only, so no choice of root can mix
incompatible entries).
"""

import contextlib
import dataclasses
import hashlib
import json
import os
import pathlib
import tempfile
import threading
import time
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Union,
)

from .jit.core import logger

try:
    import fcntl
except ImportError:  # Windows: writers proceed unlocked
    fcntl = None  # type: ignore[assignment]

# A writer waits this long for an entry's lock, then proceeds unlocked.
_LOCK_TIMEOUT_S = 10.0
_held_lock_fds: Set[int] = set()
_fd_registry_lock = threading.Lock()
_unlocked_writers: Set[str] = set()


def _close_inherited_locks() -> None:
    # A forked child must not keep holding its parent's entry locks.
    for fd in list(_held_lock_fds):
        with contextlib.suppress(OSError):
            os.close(fd)
    _held_lock_fds.clear()
    _fd_registry_lock.release()


if hasattr(os, "register_at_fork"):
    # Fork must see either a registered, open fd or a closed fd. Never hold
    # this guard while waiting for a file lock or doing cache I/O.
    os.register_at_fork(
        before=_fd_registry_lock.acquire,
        after_in_parent=_fd_registry_lock.release,
        after_in_child=_close_inherited_locks,
    )


def _lock_exclusive(fd: int) -> None:
    """flock *fd*, waiting at most ``_LOCK_TIMEOUT_S``."""
    deadline = time.monotonic() + _LOCK_TIMEOUT_S
    delay = 0.001
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"lock held for over {_LOCK_TIMEOUT_S:g} s"
                ) from None
            time.sleep(delay)
            delay = min(delay * 2, 0.05)


@contextlib.contextmanager
def _file_lock(path: pathlib.Path, writers: str) -> Iterator[None]:
    """Hold the lock file *path* for one block.

    It is opened for writing: NFS turns ``flock`` into a byte-range lock,
    which needs that for an exclusive lock. Without ``fcntl``, on a filesystem
    without ``flock``, or after waiting ``_LOCK_TIMEOUT_S`` for a stuck
    holder, the block runs unlocked, and a warning logged once names the
    affected *writers*.
    """
    fd = None
    owner_pid = os.getpid()
    try:
        if fcntl is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with _fd_registry_lock:
                    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
                    _held_lock_fds.add(fd)
                _lock_exclusive(fd)
            except OSError as e:
                if writers not in _unlocked_writers:
                    _unlocked_writers.add(writers)
                    logger.warning(
                        f"[Autotuner]: {writers} proceed without a lock: {e}"
                    )
        yield
    finally:
        if fd is not None and owner_pid == os.getpid():
            with _fd_registry_lock:
                _held_lock_fds.discard(fd)
                with contextlib.suppress(OSError):
                    os.close(fd)


# Bump the schema directory (v2 -> v3) on any incompatible change to the
# directory layout or entry format; do not add per-entry format versions.
# Entries additionally carry a structural, round-trippable "key_fields" so a
# store can be preloaded into memory.  That is additive and compatible in both
# directions -- an entry without the field is still served by lookup() and is
# simply skipped by preload(), and a reader that predates the field ignores it
# -- so by the rule above it does not warrant a bump, and existing stores keep
# working rather than being silently orphaned.
_SCHEMA = "v2"

# Sentinel for "this value has no round-trippable encoding" (distinct from a
# legitimately-stored None).
_UNENCODABLE = object()


@dataclasses.dataclass
class ReplayCoverage:
    """Bounded diagnostics for Python cache lookups in a replay region.

    Counts include every observed lookup; ``records`` retains only the first
    ``max_records`` decisions. CUDA graph replay executes no Python lookups.
    A hit describes the tuner's selection, not a backend's executed kernel.
    Read the report after leaving the context; concurrent tuning is unsupported.
    """

    max_records: int = 64
    hits: int = dataclasses.field(default=0, init=False)
    misses: int = dataclasses.field(default=0, init=False)
    skipped: int = dataclasses.field(default=0, init=False)
    dropped_records: int = dataclasses.field(default=0, init=False)
    records: list[dict[str, Any]] = dataclasses.field(default_factory=list, init=False)

    def __post_init__(self):
        if type(self.max_records) is not int or self.max_records < 0:
            raise ValueError("max_records must be a nonnegative integer")

    def _record(
        self,
        op,
        shapes,
        identity,
        *,
        status,
        source,
        runner,
        tactic,
        reasons=(),
        requested_policy=None,
        stored_policy=None,
    ):
        if status == "hit":
            self.hits += 1
        elif status == "skipped":
            self.skipped += 1
        else:
            self.misses += 1
        if len(self.records) >= self.max_records:
            self.dropped_records += 1
            return
        self.records.append(
            dict(
                op=op,
                input_shapes=shapes,
                cache_identity=identity,
                status=status,
                source=source,
                runner=runner,
                selected_tactic=repr(tactic)[:256],
                requested_policy=requested_policy,
                stored_policy=stored_policy,
                reasons=tuple(reasons),
            )
        )


@dataclasses.dataclass(frozen=True)
class MeasurementPolicy:
    """How tuning measurements are taken, matched to the deployment.

    The one decision is whether per-call HOST cost counts: under
    CUDA-graph serving it is paid once at capture (excluding it is
    correct); under eager serving it is paid on every call, and excluding
    it mis-ranks host-heavy candidates (a measured cuDNN GEMM reads ~8 us
    host-excluded but ~330 us host-included).  ``execution_mode`` states
    the deployment; capture behavior and timing implementation are
    derived from it.

    The policy is part of the store's environment identity (manifest):
    entries tuned under different policies never overwrite each other,
    and a consuming process must attach with the same policy
    (``autotune_v2(mode="replay", measurement_policy=...)``).

    Attributes:
        execution_mode:
            * ``"cuda_graph"`` — profile under real graph capture +
              replay, host cost excluded.  Capture-unsafe tactics fail
              profiling and are skipped.
            * ``"eager"`` — profile eagerly with per-call host cost
              included (no delay kernel).
            * ``"auto"`` (default) — the library decides; currently the
              legacy behavior (capture inherited from each op's
              ``TuningConfig.use_cuda_graph``, host-excluded event
              timing).  Frameworks that know their serving mode should
              pass it explicitly.
        cold_l2: Force cold-/hot-L2 profiling; ``None`` (default)
            inherits each op's ``TuningConfig.use_cold_l2_cache``.
            Orthogonal to ``execution_mode``.
        graph_timing: Hot-L2 graph measurement objective: ``"amortized"``
            averages a repeated replay window; ``"individual"`` takes the
            median of instrumented per-call intervals. ``None`` inherits the
            op's setting. Cold-L2 profiling retains its own timing path.
    """

    execution_mode: str = "auto"
    cold_l2: Optional[bool] = None
    # Internal/diagnostic override pinning the timing implementation
    # ("events" | "events_no_delay" | "cupti"); "auto" derives it from
    # execution_mode.  Used by the accuracy harness to A/B
    # implementations; explicit values are identity-bearing (manifest) so
    # diagnostic runs never overwrite default entries.
    _timer: str = "auto"
    graph_timing: Optional[str] = None

    def __post_init__(self):
        if self.graph_timing not in (None, "amortized", "individual"):
            raise ValueError(
                "MeasurementPolicy.graph_timing must be None, 'amortized', "
                f"or 'individual', got {self.graph_timing!r}"
            )
        if self.graph_timing is not None and (
            self.execution_mode == "eager" or self._timer == "cupti"
        ):
            raise ValueError(
                "MeasurementPolicy.graph_timing cannot override eager or CUPTI timing"
            )
        if self.execution_mode not in ("auto", "cuda_graph", "eager"):
            raise ValueError(
                f"MeasurementPolicy.execution_mode must be 'cuda_graph', "
                f"'eager', or 'auto', got {self.execution_mode!r}"
            )
        if self._timer not in ("auto", "cupti", "events", "events_no_delay"):
            raise ValueError(
                f"MeasurementPolicy._timer must be 'auto', 'cupti', 'events', "
                f"or 'events_no_delay', got {self._timer!r}"
            )
        if self.execution_mode == "eager" and self._timer == "cupti":
            raise ValueError(
                "MeasurementPolicy(execution_mode='eager') rejects "
                "_timer='cupti': CUPTI spans exclude per-call host cost, "
                "which eager serving pays"
            )

    @property
    def use_cuda_graph(self) -> Optional[bool]:
        """Derived from ``execution_mode``; ``None`` (mode ``"auto"``)
        inherits each op's ``TuningConfig.use_cuda_graph``."""
        if self.execution_mode == "cuda_graph":
            return True
        if self.execution_mode == "eager":
            return False
        return None

    @property
    def timer(self) -> str:
        """Effective timing implementation: ``eager`` -> events_no_delay
        (host cost measured); otherwise events, unless pinned by
        ``_timer``."""
        if self._timer != "auto":
            return self._timer
        if self.execution_mode == "eager":
            return "events_no_delay"
        return "events"

    def manifest_fields(self) -> Dict[str, str]:
        """Manifest entries for the non-inherited fields (empty if all default)."""
        fields: Dict[str, str] = {}
        if self.execution_mode != "auto":
            fields["measure_execution_mode"] = self.execution_mode
        if self.cold_l2 is not None:
            fields["measure_cold_l2"] = str(self.cold_l2)
        if self._timer != "auto":
            fields["measure_timer"] = self._timer
        if self.graph_timing is not None:
            fields["measure_graph_timing"] = self.graph_timing
        return fields


def get_default_cache_root() -> pathlib.Path:
    """Return the managed autotune cache root (env override or default)."""
    override = os.getenv("FLASHINFER_AUTOTUNE_CACHE_DIR")
    if override:
        return pathlib.Path(override)
    from .jit import env as jit_env

    return jit_env.FLASHINFER_CACHE_DIR / "autotune"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _encode_key_fields(key_fields: Any) -> Optional[Any]:
    """JSON-safe encoding of a ProfilingCacheKey.key_fields tuple, or None.

    ``file_key`` is ``str(key_fields)`` and is deliberately one-way: ``extras``
    carries torch dtypes whose ``repr`` ("torch.float8_e4m3fn") is not valid
    literal syntax, so the on-disk key cannot be parsed back.  This encodes the
    same fields structurally so a store can be read back into memory.

    Returns None if any component is outside the documented
    ``get_cache_key_extras`` contract (dtype / is-None flag / scalar value).
    Callers must treat None as "not preloadable" and fall back to a lazy read --
    never as an error.
    """

    def enc(v):
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        # Detect a torch dtype WITHOUT importing torch: this module is
        # deliberately torch-free (stdlib + logger only).
        if type(v).__module__.split(".")[0] == "torch" and type(v).__name__ == "dtype":
            return {"__dtype__": str(v).removeprefix("torch.")}
        if isinstance(v, (tuple, list)):
            out = []
            for item in v:
                e = enc(item)
                if e is _UNENCODABLE:
                    return _UNENCODABLE
                out.append(e)
            return {"__tuple__": out} if isinstance(v, tuple) else out
        return _UNENCODABLE

    encoded = enc(key_fields)
    return None if encoded is _UNENCODABLE else encoded


def _decode_key_fields(obj: Any) -> Optional[Any]:
    """Inverse of _encode_key_fields.  None if the payload is unrecognised."""

    def dec(v):
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        if isinstance(v, dict):
            if len(v) != 1:
                return _UNENCODABLE
            if isinstance(v.get("__dtype__"), str):
                # Lazy import: decoding is the only place this module needs
                # torch, and it only runs when a store is actually read.
                try:
                    import torch
                except Exception:
                    return _UNENCODABLE
                dt = getattr(torch, v["__dtype__"], None)
                return dt if isinstance(dt, torch.dtype) else _UNENCODABLE
            if isinstance(v.get("__tuple__"), list):
                items = [dec(i) for i in v["__tuple__"]]
                return (
                    _UNENCODABLE
                    if any(i is _UNENCODABLE for i in items)
                    else tuple(items)
                )
            return _UNENCODABLE
        if isinstance(v, list):
            items = [dec(i) for i in v]
            return _UNENCODABLE if any(i is _UNENCODABLE for i in items) else items
        return _UNENCODABLE

    decoded = dec(obj)
    return None if decoded is _UNENCODABLE else decoded


def _atomic_write_json(path: pathlib.Path, obj: Any, *, replace: bool = True) -> None:
    """Publish a complete file, optionally failing if *path* already exists."""
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, prefix=".autotune_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
        if not replace:
            os.link(tmp_path, path)
            os.unlink(tmp_path)
        else:
            os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


class ManagedCacheEntry(NamedTuple):
    runner: str
    tactic: Any
    profiling_policy: Optional[tuple] = None

    @classmethod
    def from_json(cls, entry):
        policy = entry.get("profiling_policy")
        return cls(
            entry["runner"],
            entry["tactic"],
            tuple(policy) if isinstance(policy, list) else None,
        )


class _ManagedAliasWinner(NamedTuple):
    """A runtime (tactic, profile) pair promoted from a read-only legacy key."""

    tactic: Any
    profile: None = None


class _ManagedCacheRecord(NamedTuple):
    runner: str
    tactic: Any
    profiling_policy: Optional[tuple]
    candidate_keys: Optional[tuple[str, ...]]

    @property
    def entry(self) -> ManagedCacheEntry:
        return ManagedCacheEntry(self.runner, self.tactic, self.profiling_policy)

    @classmethod
    def from_json(cls, entry):
        candidates = entry.get("candidate_keys")
        return cls(
            *ManagedCacheEntry.from_json(entry),
            tuple(candidates) if isinstance(candidates, list) else None,
        )


class ManagedAutotuneCache:
    """Per-entry, environment-hashed persistence for autotune winners.

    Activated by :func:`autotune_v2`. The
    :class:`~flashinfer.autotuner.AutoTuner` consults :meth:`lookup` on an
    in-memory cache miss and calls :meth:`publish` for each newly tuned
    winner; both are best-effort and never raise.
    """

    def __init__(
        self,
        manifest: Dict[str, str],
        root: Union[str, os.PathLike, None] = None,
    ):
        self.manifest = dict(manifest)
        self.manifest["cache_schema"] = _SCHEMA
        self.env_hash = hashlib.sha256(
            _canonical_json(self.manifest).encode()
        ).hexdigest()[:16]
        root = pathlib.Path(root) if root is not None else get_default_cache_root()
        self.root = root
        self.env_dir = root / _SCHEMA / self.env_hash
        self.entries_dir = self.env_dir / "entries"
        # Positive/negative lookup memos: at most one filesystem probe per
        # key until refreshed.  A concurrent process's publish becomes visible
        # after autotune_v2_reload() (or AutoTuner.clear_cache()).
        self._hits: Dict[str, _ManagedCacheRecord] = {}
        self._missing: Set[str] = set()

    def _entry_path(self, file_key: str) -> pathlib.Path:
        op_hash = hashlib.sha256(file_key.encode()).hexdigest()[:24]
        return self.entries_dir / f"{op_hash}.json"

    def _lock_path(self, file_key: str) -> pathlib.Path:
        return self.env_dir / "locks" / f"{self._entry_path(file_key).stem}.lock"

    @contextlib.contextmanager
    def _writer_lock(self, file_key: str):
        """Hold *file_key*'s writer lock for one file operation.

        Publish and a conditional discard of one entry take turns, so the
        discard's check and removal see the same record. Without ``fcntl``,
        on a filesystem without ``flock``, or after waiting
        ``_LOCK_TIMEOUT_S`` for a stuck holder, the writer proceeds unlocked.
        """
        with _file_lock(
            self._lock_path(file_key),
            f"Managed cache writers under {self.env_dir}",
        ):
            yield

    def _ensure_dirs(self) -> None:
        self.entries_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.env_dir / "manifest.json"
        # Content-addressed by env_hash: an existing manifest is identical.
        if not manifest_path.exists():
            _atomic_write_json(manifest_path, self.manifest)

    def lookup(self, file_key: str) -> Optional[ManagedCacheEntry]:
        """Return the winner and optional profiling provenance, or None.

        Any failure (missing file, malformed JSON, embedded-key mismatch)
        is a cache miss.
        """
        record = self._lookup_record(file_key)
        return record.entry if record is not None else None

    def _lookup_record(self, file_key: str) -> Optional[_ManagedCacheRecord]:
        hit = self._hits.get(file_key)
        if hit is not None:
            return hit
        if file_key in self._missing:
            return None
        path = self._entry_path(file_key)
        try:
            hit = self._read_record(path, file_key)
            self._hits[file_key] = hit
            return hit
        except FileNotFoundError:
            self._missing.add(file_key)
            return None
        except Exception as e:
            logger.warning(
                f"[Autotuner]: Ignoring invalid managed cache entry {path} "
                f"for key {file_key}: {e}. Treating as a cache miss."
            )
            self._missing.add(file_key)
            return None

    @staticmethod
    def _read_record(path: pathlib.Path, file_key: str) -> _ManagedCacheRecord:
        with open(path, "r", encoding="utf-8") as f:
            entry = json.load(f)
        # Guard against hash collisions and foreign/corrupt files: the
        # entry must embed the exact canonical key it was stored under.
        if entry["key"] != file_key:
            raise ValueError(f"embedded key mismatch (found {entry['key']!r})")
        return _ManagedCacheRecord.from_json(entry)

    def _keeps(
        self,
        path: pathlib.Path,
        file_key: str,
        keep: Callable[[_ManagedCacheRecord], bool],
    ) -> bool:
        """Whether the record at *path* stays: *keep* accepts it, or it
        exists but cannot be read or checked."""
        try:
            record = self._read_record(path, file_key)
        except FileNotFoundError:
            return False
        except OSError:
            return True
        except Exception:
            return False  # malformed, like a lookup miss
        try:
            return bool(keep(record))
        except Exception as e:
            logger.warning(
                f"[Autotuner]: Keeping managed cache entry {file_key}: "
                f"its retirement check failed: {e}"
            )
            return True

    def discard(
        self,
        file_key: str,
        keep: Optional[Callable[[_ManagedCacheRecord], bool]] = None,
    ) -> None:
        """Forget an entry before collective re-profiling (best-effort).

        With *keep*, the record on disk decides, not the lookup memos: a
        record that *keep* accepts, or that cannot be read or checked, stays.
        The check and the removal run under the entry's writer lock, which
        publish also takes, so no publish lands between them. Without *keep*
        the removal is a single unlink and takes no lock.
        """
        self._hits.pop(file_key, None)
        self._missing.add(file_key)
        path = self._entry_path(file_key)
        try:
            if keep is None:
                path.unlink(missing_ok=True)
                return
            if not os.path.exists(path):
                return
            with self._writer_lock(file_key):
                if not self._keeps(path, file_key, keep):
                    path.unlink(missing_ok=True)
        except OSError as e:
            logger.warning(
                f"[Autotuner]: Failed to remove managed cache entry {file_key}: {e}"
            )

    def publish(
        self,
        file_key: str,
        runner_name: str,
        json_tactic: Any,
        key_fields: Any = None,
        profiling_policy: Optional[tuple] = None,
        candidate_keys: Optional[tuple[str, ...]] = None,
    ) -> None:
        """Atomically persist the tuned winner for *file_key* (best-effort).

        *key_fields* is the structural form of the same key; when supplied and
        encodable it is stored alongside, enabling preload().  Optional so that
        callers that predate preloading keep working unchanged.
        *profiling_policy* records effective per-entry measurement provenance;
        absent provenance permits replay but not reuse during tuning.
        *candidate_keys* records the runners compared in a multi-runner tune.
        """
        try:
            self._ensure_dirs()
            entry = {
                "key": file_key,
                "runner": runner_name,
                "tactic": json_tactic,
            }
            if profiling_policy is not None:
                entry["profiling_policy"] = list(profiling_policy)
            if candidate_keys is not None:
                entry["candidate_keys"] = list(candidate_keys)
            # Structural, round-trippable form of the same key so the store can
            # be preloaded into memory (see preload()).  Additive: readers that
            # predate this field ignore it, and an entry without it is simply
            # not preloadable.
            if key_fields is not None:
                encoded = _encode_key_fields(key_fields)
                if encoded is not None:
                    entry["key_fields"] = encoded
            with self._writer_lock(file_key):
                _atomic_write_json(self._entry_path(file_key), entry)
            self._hits[file_key] = _ManagedCacheRecord(
                runner_name, json_tactic, profiling_policy, candidate_keys
            )
            self._missing.discard(file_key)
        except Exception as e:
            logger.warning(
                f"[Autotuner]: Failed to persist managed cache entry for "
                f"{file_key} under {self.entries_dir}: {e}. Tuning result "
                f"remains available in memory for this process."
            )

    def _install_entry(self, entry: dict) -> bool:
        """Seed a missing file without replacing a concurrent local winner."""
        key = entry["key"]
        path = self._entry_path(key)
        if path.exists():
            return False
        with self._writer_lock(key):
            try:
                _atomic_write_json(path, entry, replace=False)
            except FileExistsError:
                return False
        return True

    def preload(self) -> Tuple[list, int, int]:
        """Read every entry once, returning what can be served from memory.

        Returns ``(entries, n_total, n_skipped)`` where each item is
        ``(key_fields_tuple, ManagedCacheEntry)``.  Entries written
        before the ``key_fields`` field existed, or whose extras have no
        round-trippable encoding, are counted in *n_skipped* and left to the
        normal lazy path -- preloading is an optimisation, never a
        prerequisite.

        Every failure mode (missing dir, unreadable or malformed file) yields
        fewer preloaded entries, never an exception: the cache must not be able
        to break correctness.
        """
        entries, total, skipped = self._preload_records()
        return [(fields, record.entry) for fields, record in entries], total, skipped

    def _preload_records(self) -> Tuple[list, int, int]:
        entries: list = []
        total = skipped = 0
        try:
            paths = sorted(self.entries_dir.glob("*.json"))
        except Exception:
            return entries, 0, 0
        for path in paths:
            total += 1
            try:
                with open(path, "r", encoding="utf-8") as f:
                    entry = json.load(f)
                raw = entry.get("key_fields")
                if raw is None:
                    skipped += 1
                    continue
                fields = _decode_key_fields(raw)
                if fields is None or not isinstance(fields, tuple):
                    skipped += 1
                    continue
                # Enforce exactly what lookup() enforces.  Reading entries in
                # bulk must not become a way to bypass the store's guards:
                # the entry has to embed the canonical key it was stored
                # under, that key has to agree with the structural fields,
                # and the file has to live where that key hashes to.  A
                # corrupted or relocated entry therefore fails here and is
                # left to lookup(), which will reject it as a miss.
                if str(fields) != entry.get("key"):
                    skipped += 1
                    continue
                expect = hashlib.sha256(entry["key"].encode()).hexdigest()[:24]
                if path.stem != expect:
                    skipped += 1
                    continue
                hit = _ManagedCacheRecord.from_json(entry)
                entries.append((fields, hit))
                # Warm the string-keyed memo too, so a lookup that does build a
                # file_key (cold-miss path, load_from_file) also avoids the read.
                self._hits[entry["key"]] = hit
            except Exception:
                skipped += 1
        return entries, total, skipped

    def clear_memo(self) -> None:
        """Forget memoized lookups (e.g. after AutoTuner.clear_cache)."""
        self._hits.clear()
        self._missing.clear()

    def __repr__(self) -> str:
        return (
            f"ManagedAutotuneCache(env_dir={str(self.env_dir)!r}, "
            f"hits={len(self._hits)}, misses={len(self._missing)})"
        )


def _resolve_managed_store(
    tuner, cache_root, manifest: Dict[str, str], *, attach_ambient: bool = True
):
    """Resolve and hydrate an identity, optionally attaching it for bare serving.

    Context scopes never change the ambient pointer. Swapping and restoring
    it would overwrite another thread's intervening process attachment.
    Both scopes reuse the same store registry and persistence format.
    """
    resolved = (
        pathlib.Path(cache_root) if cache_root is not None else get_default_cache_root()
    )
    candidate = dict(manifest)
    candidate["cache_schema"] = _SCHEMA
    reg_key = (str(resolved), _canonical_json(candidate))
    with tuner._lock:
        # Reuse the store object (and its hit/miss memos) for a given
        # identity instead of rebuilding it on every switch.
        store = tuner._managed_stores.get(reg_key)
        if store is None:
            store = ManagedAutotuneCache(manifest=manifest, root=resolved)
            tuner._managed_stores[reg_key] = store
        if attach_ambient and store is not tuner._managed_cache:
            if tuner._managed_cache is not None:
                logger.info(
                    f"[Autotuner]: Re-attaching managed autotune cache at "
                    f"{resolved} (was {tuner._managed_cache.root}, "
                    f"env {tuner._managed_cache.env_hash})."
                )
            tuner._managed_cache = store
            from .autotuner.protocol import _advance_execution_generation

            _advance_execution_generation()
            # Deliberately NOT clearing _managed_decoded: it is keyed by
            # (root, env_hash, file_key), so entries decoded under other
            # identities coexist safely and are never served cross-identity.
            # Clearing here would force alternating graph/eager regions to
            # re-read disk on every switch, breaking the "post-hydrate
            # lookups are pure memory" contract.  Invalidation is explicit
            # (autotune_v2_reload / clear_cache).
            logger.info(
                f"[Autotuner]: Managed autotune cache attached for this "
                f"process: {store!r}"
            )
        _hydrate_from_store(tuner, store)
        return store


def _warn_other_environments(store) -> None:
    """Say why an empty store re-tunes when the root holds other environments.

    After an upgrade the new environment hash starts empty while the old
    directory keeps its entries; without this, the minutes of re-tuning on
    the next start have no visible cause.
    """
    others = []
    for env_dir in (store.root / _SCHEMA).glob("*/"):
        if env_dir.name == store.env_hash:
            continue
        try:
            with open(env_dir / "manifest.json", encoding="utf-8") as f:
                manifest = json.load(f)
            entries = sum(1 for _ in (env_dir / "entries").glob("*.json"))
            mtime = (env_dir / "entries").stat().st_mtime
        except (OSError, ValueError):
            continue
        if entries and isinstance(manifest, dict):
            others.append((mtime, entries, manifest))
    if not others:
        return
    _, _, latest = max(others, key=lambda o: o[0])
    diff = ", ".join(
        f"{k}: {latest.get(k)} -> {v}"
        for k, v in sorted(store.manifest.items())
        if latest.get(k) != v
    )
    logger.warning(
        f"[Autotuner]: Managed autotune cache {store.root} has no entries for "
        f"this environment; {sum(o[1] for o in others)} entries from "
        f"{len(others)} other environment(s) are not reused (most recent "
        f"differs in {diff or 'measurement policy'}). Operations are tuned "
        f"again on first use; stale environment directories under "
        f"{store.root / _SCHEMA} can be deleted."
    )


def _hydrate_from_store(tuner, store) -> None:
    """Populate the tuner's decoded-hit memo from *store*, once per identity.

    Without this, every distinct shape pays a file open + JSON decode on its
    first lookup -- an unpredictable latency spike taken mid-serving.  Reading
    the store once at attach turns that into a bounded, deterministic startup
    cost.

    Best-effort by design: any failure leaves the memo as-is and lookups fall
    back to the existing lazy read.
    """
    marker = (str(store.root), store.env_hash)
    if marker in tuner._preloaded_stores:
        return
    try:
        from .autotuner.autotuner import _json_to_tactic
        from .autotuner.protocol import _PROTOCOL_KEY, _protocol_cache_key

        entries, total, skipped = store._preload_records()
        for key_fields, entry in entries:
            if key_fields[:1] == (_PROTOCOL_KEY,):
                try:
                    _, namespace, key = key_fields
                    _protocol_cache_key(namespace, key)
                    if entry.runner != namespace:
                        raise ValueError("protocol identifier mismatch")
                except (ValueError, TypeError) as exc:
                    logger.warning(f"[Autotuner]: Ignoring protocol entry: {exc}")
                    continue
                records = tuner._protocol_record_partitions.setdefault(
                    marker, {}
                ).setdefault(namespace, {})
                records.setdefault(key, entry.tactic)
                continue
            memo_key = (*marker, key_fields)
            tuner._managed_decoded.setdefault(
                memo_key, entry._replace(tactic=_json_to_tactic(entry.tactic))
            )
        tuner._preloaded_stores.add(marker)
        if total:
            logger.info(
                f"[Autotuner]: Preloaded {len(entries)}/{total} managed cache "
                f"entries into memory"
                + (f" ({skipped} not preloadable, served lazily)" if skipped else "")
            )
        else:
            _warn_other_environments(store)
    except Exception as e:  # never let a cache optimisation break serving
        logger.warning(
            f"[Autotuner]: Managed cache preload skipped ({e}); entries will "
            f"be read lazily."
        )


def _managed_manifest(policy: Optional[MeasurementPolicy]) -> Dict[str, str]:
    from .autotuner import _collect_metadata

    manifest = _collect_metadata()
    if policy is not None:
        manifest.update(policy.manifest_fields())
    return manifest


def export_autotune_cache() -> bytes:
    """Export runner winners used by this process in the active v2 store.

    Call after warmup, before clearing or reloading the winners. For a
    context-scoped store, call inside the context. Entries merely preloaded
    from disk, hits found only through a read-only legacy alias, and
    delegated tuning protocols are excluded.
    """
    from .autotuner import AutoTuner, _tactic_to_json

    tuner = AutoTuner.get()
    with tuner._lock:
        store = tuner._active_managed_store
        if store is None:
            raise RuntimeError("export requires a persistent autotune_v2 store")
        identity = (str(store.root), store.env_hash)
        # The selected tactic may have been resolved to a process-local
        # descriptor. Only the original managed record can travel.
        entries = {}
        for key, winner in tuner._winner_cache().items():
            # On an alias hit the current key can still have a decoded record
            # that failed validation or was blocked in this process.
            if isinstance(winner, _ManagedAliasWinner):
                continue
            record = tuner._managed_decoded.get((*identity, key.key_fields))
            file_key = key.file_key
            if record is None or file_key in entries:
                continue
            fields = _encode_key_fields(key.key_fields)
            # An IntEnum, for example, becomes a plain int on the wire.
            # A key that changes spelling must not invalidate the whole export.
            if (
                fields is None
                or str(_decode_key_fields(json.loads(_canonical_json(fields))))
                != file_key
            ):
                continue
            entries[file_key] = {
                **record._asdict(),
                "key": file_key,
                "key_fields": fields,
                "tactic": _tactic_to_json(record.tactic),
            }
    payload = _canonical_json(
        {"manifest": store.manifest, "entries": list(entries.values())}
    ).encode()
    return hashlib.sha256(payload).digest() + payload


def install_autotune_cache(
    data: bytes,
    *,
    cache_root: Union[str, os.PathLike, None] = None,
    measurement_policy: Optional[MeasurementPolicy] = None,
) -> int:
    """Seed a local store from a trusted peer before its first attachment.

    Return the number of newly installed entries. Reject corrupt or
    incompatible exports with ValueError before writing. Publication is
    atomic per entry: an I/O failure can leave a subset installed. The
    caller can still warm up normally and tune any missing profiles.
    """
    from .autotuner import AutoTuner

    checksum, payload = data[:32], data[32:]
    if checksum != hashlib.sha256(payload).digest():
        raise ValueError("invalid autotune cache checksum")
    bundle = json.loads(payload)
    store = ManagedAutotuneCache(_managed_manifest(measurement_policy), cache_root)
    if not isinstance(bundle, dict) or bundle.get("manifest") != store.manifest:
        raise ValueError("autotune cache environment or measurement policy mismatch")
    entries = bundle.get("entries")
    if not isinstance(entries, list):
        raise ValueError("invalid autotune cache entries")
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("invalid autotune cache entry")
        fields = _decode_key_fields(entry.get("key_fields"))
        if (
            not isinstance(fields, tuple)
            or len(fields) != 4
            or str(fields) != entry.get("key")
            or fields[1] != entry.get("runner")
            or "tactic" not in entry
        ):
            raise ValueError("invalid autotune cache entry")
        # Preload uses these fields as a dictionary key. A nested JSON list
        # can survive the string check but would abort hydration.
        try:
            hash(fields)
        except TypeError as exc:
            raise ValueError("invalid autotune cache entry") from exc

    tuner = AutoTuner.get()
    with tuner._lock:
        # Resolve aliases only on install. Normal attachment keeps its
        # existing identity and does not need filesystem probes.
        roots = [
            registered.root
            for registered in tuner._managed_stores.values()
            if registered.manifest == store.manifest
        ]
        if roots and (
            store.root in roots
            or store.root.resolve() in (root.resolve() for root in roots)
        ):
            raise RuntimeError("install before attaching the target autotune_v2 store")
        if entries:
            store._ensure_dirs()
        return sum(store._install_entry(entry) for entry in entries)


def autotune_v2_reload() -> None:
    """Rank-consistency finalize step: drop in-process winners so later
    lookups re-read the (shared) managed store.

    Homogeneous ranks tuning concurrently into one store may each hold a
    locally-measured winner in memory that differs from the store's final
    (last valid publish wins) entry.  Calling this on every rank AFTER a
    barrier that follows tuning makes all ranks serve byte-identical
    tactics — the divergence class behind NCCL symmetric-memory deadlocks
    (issue #3186; composes with ``set_autotune_process_group``, which fixes
    the in-session window).

    Only meaningful when tuning published to a store: winners that were
    never published (e.g. ``persistent_cache=False`` segments) fall back to
    heuristics after the reload.

    Call outside context-scoped caches. Reload clears all in-process
    partitions and eagerly hydrates the ambient store; scoped stores hydrate
    when next selected. Reload inside a context scope raises ``RuntimeError``.
    """
    from .autotuner import AutoTuner
    from .autotuner.protocol import _advance_execution_generation

    tuner = AutoTuner.get()
    if tuner._v2_local.active and tuner._v2_local.cache_scope == "context":
        raise RuntimeError("reload inside a context-scoped cache is not supported")
    with tuner._lock:
        tuner.profiling_cache.clear()
        tuner._ranked_tactics_cache.clear()
        tuner._ranked_tactics_partitions.clear()
        tuner._winner_partitions.clear()
        tuner._protocol_record_partitions.clear()
        tuner._protocol_cache_generation += 1
        tuner._profiling_cache_policies.clear()
        tuner._profiling_cache_selections.clear()
        tuner._profiling_cache_candidates.clear()
        tuner._managed_decoded.clear()
        # Drop the hydration markers so every store re-hydrates on its next
        # attach instead of silently degrading to lazy per-key disk reads.
        tuner._preloaded_stores.clear()
        for registered_store in tuner._managed_stores.values():
            registered_store.clear_memo()
        store = tuner._managed_cache
        if store is not None:
            store.clear_memo()
            # Re-hydrate the ambient store right away: reload runs at a
            # post-tuning barrier, which is exactly when a bulk read of the
            # store's final published state is wanted -- serving afterwards
            # is warm from memory rather than paying a disk read per key.
            _hydrate_from_store(tuner, store)
        _advance_execution_generation()
    logger.info(
        "[Autotuner]: autotune_v2_reload(): in-memory winners dropped; "
        "lookups now serve the managed store's current state."
    )


@contextlib.contextmanager
def autotune_v2(
    mode: str = "tune",
    persistent_cache: bool = True,
    cache_root: Union[str, os.PathLike, None] = None,
    measurement_policy: Optional[MeasurementPolicy] = None,
    *,
    cache_scope: str = "process",
    replay_report: Optional[ReplayCoverage] = None,
    strict_replay: bool = False,
    tuning_buckets: Optional[Tuple[int, ...]] = None,
    round_up: Optional[bool] = None,
    skip_ops: Optional[Union[str, Set[str]]] = None,
    max_candidates: Optional[int] = None,
    tactic_overrides: Any = None,
):
    """Autotune with FlashInfer-managed on-disk persistence (experimental v2).

    A standalone entry point, deliberately disjoint from
    :func:`flashinfer.autotune`'s legacy ``cache=<json path>`` persistence so
    the v2 design can iterate without inheriting v1 semantics.  Tuning
    behavior (runner registration, bucketing, profiling, the in-memory
    ``profiling_cache``) is shared with :func:`flashinfer.autotune`; only
    persistence differs.

    ``mode`` names what the context does (a positive action, not a
    negated flag); ``persistent_cache`` is the orthogonal disk toggle:

    ===============  =====================  ==================================
    ``mode``         ``persistent_cache``   meaning
    ===============  =====================  ==================================
    ``"tune"``       True (default)         tune misses, publish to disk
    ``"tune"``       False                  tune in-memory only (no disk I/O)
    ``"replay"``     True                   serve from the on-disk cache
                                            (no profiling)
    ``"replay"``     False                  memory-only replay (see note)
    ===============  =====================  ==================================

    ``mode="replay"`` is the serving path: it replays previously tuned
    winners without paying any profiling cost (it does **not** discard
    tuning results — that is what the negated ``enable_tuning=False`` it
    replaced read like).  With ``persistent_cache=False`` it is
    *memory-only replay*: ``persistent_cache=False`` forbids disk for the
    context, so an on-disk store hydrated earlier is **not** consulted; it
    serves only what is already in the in-memory winner cache (e.g. tuned
    in-memory earlier this process).

    **Attach semantics**: by default, ``persistent_cache=True`` attaches the managed
    store for the remainder of the process (like v1's ``load_configs``),
    so inference *after* the context exits keeps reusing on-disk entries.
    Publishing only happens while tuning inside a context.  See the module
    docstring for the store's layout and failure rules.

    Args:
        mode: ``"tune"`` (default) profiles uncovered shapes and publishes
            winners; ``"replay"`` only serves already-tuned winners (no
            profiling).
        persistent_cache: If ``True`` (default), attach the managed
            on-disk store (read + publish).  If ``False``, do not touch
            the filesystem -- for environments where disk access is
            unwanted.  Note: a store attached earlier in the process
            remains attached (detach is not supported yet); a process
            that never wants disk I/O should always pass ``False``.
        cache_root: Optional cache root **directory** (placement only --
            the schema and environment namespaces live below it, so no
            choice of root can mix incompatible entries).  Defaults to
            ``FLASHINFER_CACHE_DIR/autotune``, overridable with the
            ``FLASHINFER_AUTOTUNE_CACHE_DIR`` environment variable.
        cache_scope: ``"process"`` (default) attaches the store for bare
            serving after exit. ``"context"`` selects it only inside the
            context, without changing the ambient store. An identified
            context (a managed store or nonempty measurement policy) ignores
            legacy-loaded and bundled configs. With persistence disabled and
            no policy, legacy memory/file behavior is unchanged. Use the same
            identity for tuning and capture-time lookup; graph replay itself
            runs no Python lookup. Nested v2 contexts and scoped reload are
            unsupported. Concurrent tuning/serving and distributed scoped
            stores require separate qualification.
        replay_report: Optional bounded report for ``mode="replay"``. Records
            hits, fallback misses and explicit ``skip_ops`` exclusions, with
            selected runner/tactic and cache source. Backend-internal fallback
            is not observable here. Profiling is forbidden while reporting.
        strict_replay: Require a policy-compatible cached winner for every
            non-skipped operation. Only supported for identified context scopes
            in single-rank replay, before or during capture-time lookup. Run
            all planned profiles through replay before capturing. A miss raises
            without profiling or publishing replacement winners. A valid tactic
            override satisfies strict replay as ``source="override"`` without a
            stored measured winner (and does not establish measured cache
            coverage). Creates a report if none was supplied; the context
            yields that report. Defaults to False.
        tuning_buckets: Forwarded to :func:`flashinfer.autotune`.
        round_up: Forwarded to :func:`flashinfer.autotune`.  Context-
            scoped: post-context lookups use each op's default bucket
            mapper, so leave ``None`` unless tuning and serving share one
            context.
        skip_ops: Forwarded to :func:`flashinfer.autotune`; quarantines
            specific ``custom_op`` names (e.g. an op whose tuning
            crashes) without losing autotune for everything else.
        max_candidates: Forwarded to :func:`flashinfer.autotune`; per-bucket
            candidate budget (``0`` requests full search).
        tactic_overrides: Forwarded to :func:`flashinfer.autotune`; external
            JSON file path or mapping pinning specific tactics. Valid overrides
            also count as hits under ``strict_replay=True`` without a stored
            measured winner.
        measurement_policy: Optional :class:`MeasurementPolicy` -- measure
            tactics the way the deployment runs:
            ``MeasurementPolicy(execution_mode="cuda_graph")`` or
            ``MeasurementPolicy(execution_mode="eager")``.  Part of the
            store identity; consumers must attach with the same policy.

    Examples::

        # Tune once; entries are published as they are tuned.
        with autotune_v2():
            model(inputs)

        # Any later process in the same environment: hydrate + serve.
        with autotune_v2(mode="replay"):
            pass
        model(inputs)  # reuses tuned winners, no context needed
    """
    from .autotuner import (
        AutoTuner,
        autotune,
        get_autotune_process_group,
    )

    if mode not in ("tune", "replay"):
        raise ValueError(
            f"mode must be 'tune' or 'replay', got {mode!r}; use 'replay' to "
            f"serve already-tuned winners without profiling."
        )
    if not isinstance(persistent_cache, bool):
        # Catch autotune_v2(persistent_cache="/some/path") early: any truthy
        # object would silently enable persistence at the DEFAULT root.
        raise TypeError(
            f"persistent_cache must be a bool, got "
            f"{type(persistent_cache).__name__!r}; to place the store, pass "
            f"cache_root=<directory> instead."
        )
    if cache_scope not in ("process", "context"):
        raise ValueError("cache_scope must be 'process' or 'context'")
    if not isinstance(strict_replay, bool):
        raise TypeError("strict_replay must be a bool")
    if replay_report is not None and not isinstance(replay_report, ReplayCoverage):
        raise TypeError("replay_report must be ReplayCoverage or None")
    if mode != "replay" and (strict_replay or replay_report is not None):
        raise ValueError("replay diagnostics require mode='replay'")
    if strict_replay:
        import torch.distributed as dist

        if cache_scope != "context" or not (
            persistent_cache
            or (measurement_policy and measurement_policy.manifest_fields())
        ):
            raise ValueError(
                "strict_replay requires an identified context-scoped cache"
            )
        if get_autotune_process_group() is not None or (
            dist.is_initialized() and dist.get_world_size() > 1
        ):
            raise RuntimeError(
                "strict_replay requires single-rank execution; use replay_report "
                "and coordinate distributed coverage validation before capture"
            )
        if replay_report is None:
            replay_report = ReplayCoverage()
    enable_tuning = mode == "tune"

    tuner = AutoTuner.get()
    if replay_report is not None and tuner.is_tuning_mode:
        raise RuntimeError("replay diagnostics cannot run while tuning is enabled")
    # autotune_v2 does not nest: a v2-inside-v2 context would have ambiguous
    # store/policy targeting (which store does the outer's later work publish
    # to?).  Fail fast instead of silently last-wins.  Nesting a plain v1
    # autotune() inside or around autotune_v2 is fine and stays supported.
    if tuner._v2_local.active:
        raise RuntimeError(
            "nested autotune_v2 contexts are unsupported: an autotune_v2 "
            "context is already open on this thread.  Use one context per "
            "warmup/serving region; nesting a plain autotune() is fine."
        )
    # Enter the delegated context first: if its argument validation fails,
    # this context has no lasting side effects (no attach, no policy set).
    with autotune(
        enable_tuning,
        tuning_buckets=tuning_buckets,
        round_up=round_up,
        skip_ops=skip_ops,
        max_candidates=max_candidates,
        tactic_overrides=tactic_overrides,
    ):
        if persistent_cache:
            store = _resolve_managed_store(
                tuner,
                cache_root,
                _managed_manifest(measurement_policy),
                attach_ambient=cache_scope == "process",
            )
            if enable_tuning and not any(store.entries_dir.glob("*.json")):
                from .autotuner.autotuner import _log_cold_cache_hint

                _log_cold_cache_hint(str(store.root))
        else:
            # Disk forbidden for this context: lookups and publishes skip the
            # managed store even if one is attached as ambient (the ambient
            # remains for bare serving outside this context).
            store = None
            if tuner._managed_cache is not None:
                logger.info(
                    "[Autotuner]: autotune_v2(persistent_cache=False): disk "
                    "access disabled inside this context; the previously "
                    "attached store remains active for serving outside it."
                )
        local = tuner._v2_local
        local.active = True
        local.store = store
        local.measure = measurement_policy
        local.cache_scope = cache_scope
        local.replay_report = replay_report
        local.strict_replay = strict_replay
        try:
            yield replay_report
        finally:
            local.active = False
            local.store = None
            local.measure = None
            local.cache_scope = "process"
            local.replay_report = None
            local.strict_replay = False
