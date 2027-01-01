"""
Copyright (c) 2025 by FlashInfer team.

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

import enum
import fnmatch
import functools
import inspect
import itertools
import json
import logging
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple, Optional, cast
import contextlib
import importlib
import torch


def _warn_from_external_caller(message: str, category: type[Warning]) -> None:
    """Emit a warning at the first caller outside the FlashInfer package.

    Callers own warning messages, categories and any deduplication. Walking the
    frames keeps attribution independent of internal decorators and helpers.
    ``contextlib`` frames, which enter a context manager's body, are skipped.
    """
    frame = inspect.currentframe()
    stacklevel = 1
    package = __package__
    try:
        while frame is not None:
            module = frame.f_globals.get("__name__", "")
            if module not in (package, "contextlib") and not module.startswith(
                package + "."
            ):
                break
            stacklevel += 1
            frame = frame.f_back
    finally:
        del frame
    warnings.warn(message, category, stacklevel=stacklevel)


# Helper function to substitute %i with process ID in file paths
def _substitute_process_id(path: str) -> str:
    """
    Replace %i with the current process ID in a path.

    This is useful for multi-process/multi-GPU environments where each process
    needs its own log file.
    """
    if "%i" in path:
        return path.replace("%i", str(os.getpid()))
    return path


# Read environment variables once at module load time
_API_LOG_LEVEL = int(os.environ.get("FLASHINFER_LOGLEVEL", "0"))
_API_LOG_DEST = _substitute_process_id(os.environ.get("FLASHINFER_LOGDEST", "stdout"))

# Configuration for Level 10 tensor dumping
_DUMP_DIR = os.environ.get("FLASHINFER_DUMP_DIR", "flashinfer_dumps")
_DUMP_MAX_SIZE_GB = float(os.environ.get("FLASHINFER_DUMP_MAX_SIZE_GB", "20"))
_DUMP_MAX_COUNT = int(os.environ.get("FLASHINFER_DUMP_MAX_COUNT", "1000"))

# Dump filtering: include/exclude patterns (fnmatch-style, comma-separated)
# Examples: "*decode*,*prefill*" or "BatchDecodeWrapper.run,mm_fp8"
_DUMP_INCLUDE = os.environ.get("FLASHINFER_DUMP_INCLUDE", "")
_DUMP_EXCLUDE = os.environ.get("FLASHINFER_DUMP_EXCLUDE", "")
_DUMP_INCLUDE_PATTERNS = [p.strip() for p in _DUMP_INCLUDE.split(",") if p.strip()]
_DUMP_EXCLUDE_PATTERNS = [p.strip() for p in _DUMP_EXCLUDE.split(",") if p.strip()]

# SafeTensors format option (default: use torch.save which preserves stride/contiguity)
_DUMP_SAFETENSORS = os.environ.get("FLASHINFER_DUMP_SAFETENSORS", "0") == "1"
_DUMP_GRAPH_SNAPSHOTS = os.environ.get("FLASHINFER_DUMP_GRAPH_SNAPSHOTS", "0") == "1"

_CUDA_GRAPH_CAPTURE_STACK: List[int] = []


def _current_capture_graph_id() -> Optional[int]:
    return _CUDA_GRAPH_CAPTURE_STACK[-1] if _CUDA_GRAPH_CAPTURE_STACK else None


def _drop_capture_graph_id(graph_id: int) -> None:
    if _CUDA_GRAPH_CAPTURE_STACK and _CUDA_GRAPH_CAPTURE_STACK[-1] == graph_id:
        _CUDA_GRAPH_CAPTURE_STACK.pop()
        return
    with contextlib.suppress(ValueError):
        _CUDA_GRAPH_CAPTURE_STACK.remove(graph_id)


# Global tracking for dump limits (reset per process)
_dump_count = 0
_dump_total_size_bytes = 0
_dump_call_counter = {}  # Track call count per function
_session_jsonl_initialized = False  # Track if session.jsonl header was written

# Create logger using Python's logging library
_logger = logging.getLogger("flashinfer.api")


def _setup_logger():
    """Set up the logger based on environment variables."""
    if _API_LOG_LEVEL == 0:
        # Completely disable logging for zero overhead
        _logger.addHandler(logging.NullHandler())
        _logger.setLevel(logging.CRITICAL + 1)  # Higher than any level
        return

    # All enabled levels use loggging.DEBUG; verbosity is controlled by FLASHINFER_LOGLEVEL instead
    _logger.setLevel(logging.DEBUG)

    # Remove any existing handlers
    _logger.handlers.clear()

    # Create handler based on destination
    if _API_LOG_DEST == "stdout":
        handler = logging.StreamHandler(sys.stdout)
    elif _API_LOG_DEST == "stderr":
        handler = logging.StreamHandler(sys.stderr)
    else:
        handler = logging.FileHandler(_API_LOG_DEST, mode="a")

    # Use a simple formatter (we'll add timestamps manually to key lines)
    formatter = logging.Formatter("%(message)s")
    handler.setFormatter(formatter)

    _logger.addHandler(handler)
    _logger.propagate = False  # Don't propagate to root logger


# Initialize logger at module load time
_setup_logger()


def _install_cuda_graph_dump_autoflush() -> None:
    """Register fallback hooks so ``flush_graph_dumps()`` runs once per
    process at shutdown (or on a SIGTERM from a controlling parent like
    sglang's launcher).

    Idempotent — safe to call from every process. Must run on import in
    every process that imports flashinfer when ``FLASHINFER_LOGLEVEL>=10``,
    because sglang spawns TP worker processes via
    ``multiprocessing.spawn`` and each worker gets a fresh Python
    interpreter that re-imports flashinfer; an install only in the parent
    would not propagate.

    Why is this expensive? sglang captures one cuda graph per
    decode batch-size bucket and per layer per TP rank, which builds up
    a few hundred entries in ``_PENDING_GRAPH_DUMPS`` per worker. Calling
    ``flush_graph_dumps()`` after every ``CUDAGraph.replay()`` then runs
    a few hundred ``save_file`` calls per decode token, dropping decode
    throughput sharply when ``DUMP_DIR`` is on NFS. Level-10 dumping is a
    debugging/reproducibility mode, so when CUDA graph dumping is active we
    prefer correctness and preserve every replay by flushing after
    ``CUDAGraph.replay()``. Each flush writes an immutable
    ``graph_flushes/flush_XXXX`` snapshot.

    Risks/limitations: an unclean abort (kill -9) loses the flush.
    SIGTERM is fine because we install a handler that runs the flush
    before re-raising the default behaviour. Normal Python exit (e.g.
    after sglang.launch_server returns) goes through ``atexit``.
    """
    if _API_LOG_LEVEL < 10:
        return
    try:
        import atexit
        import signal
        import torch  # noqa: F401 - kept for parity with prior version
    except Exception:  # pragma: no cover
        return

    if getattr(_install_cuda_graph_dump_autoflush, "_done", False):
        return
    _install_cuda_graph_dump_autoflush._done = True  # type: ignore[attr-defined]

    def _do_flush(reason: str) -> None:
        try:
            n = flush_graph_dumps()
            if n > 0:
                _logger.info(f"flush_graph_dumps ({reason}): wrote {n} pending entries")
        except Exception as exc:
            _logger.error(f"flush_graph_dumps ({reason}) failed: {exc}")

    atexit.register(_do_flush, "atexit")

    # SIGTERM handler that flushes then chains to whatever was previously
    # registered (sglang's launcher installs its own; preserve it).
    _prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _sigterm_flush(signum, frame):
        _do_flush("SIGTERM")
        if callable(_prev_sigterm):
            _prev_sigterm(signum, frame)
        elif _prev_sigterm == signal.SIG_DFL:
            # Default behaviour: terminate. Re-raise after our flush.
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)

    # Not the main thread → can't install signal handler. Atexit is still
    # in place, which covers the typical sglang shutdown path.
    import contextlib

    with contextlib.suppress(ValueError, OSError):
        signal.signal(signal.SIGTERM, _sigterm_flush)


def _restore_cuda_graph_hooks() -> None:
    """Restore CUDA graph methods wrapped by api_logging.

    Primarily useful when tests reload this module with different environment
    variables in the same process. In normal use these hooks live for the
    process lifetime.
    """
    with contextlib.suppress(Exception):
        graph_cls = torch.cuda.CUDAGraph
        current = graph_cls.replay
        original = getattr(current, "_flashinfer_original_replay", None)
        if original is not None:
            graph_cls.replay = original

        current = graph_cls.capture_begin
        original = getattr(current, "_flashinfer_original_capture_begin", None)
        if original is not None:
            graph_cls.capture_begin = original

        current = graph_cls.capture_end
        original = getattr(current, "_flashinfer_original_capture_end", None)
        if original is not None:
            graph_cls.capture_end = original

        _CUDA_GRAPH_CAPTURE_STACK.clear()


def _install_cuda_graph_hooks() -> None:
    """Install CUDA graph hooks for level-10 dumping.

    Two hooks are useful for production inference engines where modifying the
    engine is inconvenient:

    * ``CUDAGraph.replay()`` is wrapped so :func:`flush_graph_dumps` runs after
      every replay for the entries captured by that graph. This preserves every
      replay as a ``graph_flushes/flush_XXXX`` snapshot, but is expensive.
    * ``CUDAGraph.capture_begin``/``capture_end`` are wrapped so captured dump
      entries are associated with the graph that owns them.
    """
    try:
        graph_cls = torch.cuda.CUDAGraph
    except Exception:
        return

    if _API_LOG_LEVEL < 10:
        _restore_cuda_graph_hooks()
        return

    # Always normalize stale wrappers from a previous module reload before
    # installing wrappers that close over this module's globals.
    replay_original = getattr(
        graph_cls.replay, "_flashinfer_original_replay", graph_cls.replay
    )
    capture_begin_original = getattr(
        graph_cls.capture_begin,
        "_flashinfer_original_capture_begin",
        graph_cls.capture_begin,
    )
    capture_end_original = getattr(
        graph_cls.capture_end,
        "_flashinfer_original_capture_end",
        graph_cls.capture_end,
    )

    @functools.wraps(replay_original)
    def _flashinfer_replay_with_flush(self, *args, **kwargs):
        result = replay_original(self, *args, **kwargs)
        try:
            n = _flush_graph_dumps(graph_id=id(self))
            if n > 0:
                _logger.debug(
                    f"flush_graph_dumps (CUDAGraph.replay): wrote {n} pending entries"
                )
        except Exception as exc:
            _logger.error(f"flush_graph_dumps (CUDAGraph.replay) failed: {exc}")
        return result

    cast(
        Any, _flashinfer_replay_with_flush
    )._flashinfer_original_replay = replay_original
    graph_cls.replay = _flashinfer_replay_with_flush

    @functools.wraps(capture_begin_original)
    def _flashinfer_capture_begin(self, *args, **kwargs):
        graph_id = id(self)
        _CUDA_GRAPH_CAPTURE_STACK.append(graph_id)
        try:
            return capture_begin_original(self, *args, **kwargs)
        except Exception:
            _drop_capture_graph_id(graph_id)
            raise

    @functools.wraps(capture_end_original)
    def _flashinfer_capture_end(self, *args, **kwargs):
        try:
            return capture_end_original(self, *args, **kwargs)
        finally:
            _drop_capture_graph_id(id(self))

    cast(
        Any, _flashinfer_capture_begin
    )._flashinfer_original_capture_begin = capture_begin_original
    graph_cls.capture_begin = _flashinfer_capture_begin
    cast(
        Any, _flashinfer_capture_end
    )._flashinfer_original_capture_end = capture_end_original
    graph_cls.capture_end = _flashinfer_capture_end


_install_cuda_graph_dump_autoflush()
_install_cuda_graph_hooks()


def _get_timestamp() -> str:
    """Get current timestamp in the format [YYYY-MM-DD HH:MM:SS]."""
    return datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")


def _warn_dump():
    """Warn users about security implications of Level 10 logging."""
    if _API_LOG_LEVEL >= 10:
        print("=" * 80)
        print(
            "WARNING: FlashInfer API Logging is set to Level 10 (Tensor Dumping).\n"
            "This will dump ALL input and outputs including tensors for FlashInfer APIs to disk in\n"
            "the configured dump directory. Ensure that you are NOT processing sensitive data\n"
            "or that the dump directory is secure. To disable dumping, unset FLASHINFER_LOGLEVEL or\n"
            "set it to below 10. For more information, see https://docs.flashinfer.ai/logging.html"
        )
        print(f"Current dump directory is: {_DUMP_DIR}")
        if _DUMP_SAFETENSORS:
            print(
                "⚠️  SAFETENSORS mode enabled: tensor stride/non-contiguity will NOT be preserved.\n"
                "    Tensors will be saved as contiguous. Use torch.save (default) to preserve strides."
            )
        if _DUMP_INCLUDE_PATTERNS:
            print(f"Include filter: {_DUMP_INCLUDE_PATTERNS}")
        if _DUMP_EXCLUDE_PATTERNS:
            print(f"Exclude filter: {_DUMP_EXCLUDE_PATTERNS}")
        print(
            "CUDA graph replay hook enabled: flush_graph_dumps() will run "
            "after every torch.cuda.CUDAGraph.replay()."
        )
        print(
            "CUDA graph capture stores tensor references and materializes "
            "snapshots after every replay."
        )
        print("=" * 80)


def _should_dump_function(func_name: str) -> bool:
    """
    Check if a function should be dumped based on include/exclude filters.

    Uses fnmatch-style patterns (wildcards: * for any chars, ? for single char).
    Matching is case-sensitive.

    Parameters
    ----------
    func_name : str
        The function name to check. For class methods, this is formatted as
        "ClassName.method_name" (e.g., "BatchDecodeWrapper.run").

    Returns
    -------
    bool
        True if the function should be dumped, False otherwise.

    Filter Logic
    ------------
    1. If FLASHINFER_DUMP_INCLUDE is set:
       - Function must match at least one include pattern
       - If it doesn't match any, return False (skip dump)
    2. If FLASHINFER_DUMP_EXCLUDE is set:
       - If function matches any exclude pattern, return False (skip dump)
    3. Otherwise, return True (dump the function)
    """
    # If include patterns are specified, func must match at least one
    if _DUMP_INCLUDE_PATTERNS:
        if not any(fnmatch.fnmatch(func_name, pat) for pat in _DUMP_INCLUDE_PATTERNS):
            return False

    # If exclude patterns are specified, func must not match any
    if _DUMP_EXCLUDE_PATTERNS:
        if any(fnmatch.fnmatch(func_name, pat) for pat in _DUMP_EXCLUDE_PATTERNS):
            return False

    return True


def _append_to_jsonl(filepath: Path, record: Dict[str, Any]) -> None:
    """
    Append a JSON record as a single line to a JSONL file.

    Parameters
    ----------
    filepath : Path
        Path to the JSONL file
    record : Dict[str, Any]
        Record to append (will be serialized as single-line JSON)
    """
    with open(filepath, "a") as f:
        f.write(json.dumps(record) + "\n")


def _read_jsonl_last_record(filepath: Path) -> Optional[Dict[str, Any]]:
    """
    Read the last record from a JSONL file.

    For metadata.jsonl, this returns the most complete state (completed if available,
    otherwise inputs_saved).

    Parameters
    ----------
    filepath : Path
        Path to the JSONL file

    Returns
    -------
    Optional[Dict[str, Any]]
        The last record, or None if file is empty/doesn't exist
    """
    if not filepath.exists():
        return None

    last_line = None
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                last_line = line

    if last_line:
        return json.loads(last_line)
    return None


def _get_tensor_size_bytes(tensor: torch.Tensor) -> int:
    """Calculate the size of a tensor in bytes."""
    return tensor.element_size() * tensor.nelement()


def _serialize_tensor_metadata(tensor: torch.Tensor) -> Dict[str, Any]:
    """Serialize tensor metadata without reading tensor contents."""
    return {
        "type": "torch.Tensor",
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "stride": list(tensor.stride()),
        "device": str(tensor.device),
        "requires_grad": tensor.requires_grad,
        "is_contiguous": tensor.is_contiguous(),
    }


def _serialize_value(value: Any, depth: int = 0) -> Any:
    """
    Convert a non-tensor value to a JSON-serializable format for metadata.

    This function is intended for serializing API input/output metadata. Tensor
    values are represented by metadata only, including when nested in containers.
    """
    try:
        if isinstance(value, torch.Tensor):
            return _serialize_tensor_metadata(value)
        elif isinstance(value, torch.dtype):
            # Special handling for torch.dtype
            return {
                "type": "torch.dtype",
                "value": str(value),  # e.g., "torch.bfloat16"
            }
        elif isinstance(value, enum.Enum):
            return {
                "type": "enum",
                "name": f"{type(value).__name__}.{value.name}",
                "value": value.value,
            }
        elif isinstance(value, (int, float, str, bool, type(None))):
            return value

        # Do not call str()/repr() on containers that may hold CUDA tensors.
        # Tensor repr can read device data and invalidate CUDA graph capture.
        elif isinstance(value, (list, tuple)):
            if depth >= 3:
                return {
                    "type": type(value).__name__,
                    "length": len(value),
                    "truncated": True,
                }
            max_items = 16
            return {
                "type": type(value).__name__,
                "length": len(value),
                "items": [_serialize_value(v, depth + 1) for v in value[:max_items]],
                "truncated": len(value) > max_items,
            }
        elif isinstance(value, dict):
            if depth >= 3:
                return {
                    "type": "dict",
                    "length": len(value),
                    "truncated": True,
                }
            max_items = 16
            items = []
            for i, (k, v) in enumerate(value.items()):
                if i >= max_items:
                    break
                items.append(
                    {
                        "key": _serialize_value(k, depth + 1),
                        "value": _serialize_value(v, depth + 1),
                    }
                )
            return {
                "type": "dict",
                "length": len(value),
                "items": items,
                "truncated": len(value) > max_items,
            }
        else:
            return {
                "type": type(value).__name__,
                "repr": str(value)[:1000],
            }
    except Exception:
        return {
            "type": type(value).__name__,
            "repr": "<not serializable>",
        }


def _stage_tensor_for_dump(tensor: torch.Tensor, graph_capture: bool) -> torch.Tensor:
    """Prepare a tensor for dump without mutating CUDA graph capture."""
    if graph_capture:
        # Snapshot planning needs the original object identity as well as storage
        # geometry. Staging detaches after recording that identity.
        return tensor if _DUMP_GRAPH_SNAPSHOTS else tensor.detach()
    if tensor.is_cuda:
        return tensor.cpu()
    return tensor


def _extract_value_for_dump(
    value: Any,
    key_prefix: str,
    tensors: Dict[str, torch.Tensor],
    graph_capture: bool,
    depth: int = 0,
) -> Any:
    """Serialize a value and recursively extract any nested tensors."""
    if isinstance(value, torch.Tensor):
        tensors[key_prefix] = _stage_tensor_for_dump(value, graph_capture)
        metadata = _serialize_tensor_metadata(value)
        metadata["tensor_key"] = key_prefix
        return metadata

    if isinstance(value, (list, tuple)):
        if depth >= 8:
            return {
                "type": type(value).__name__,
                "length": len(value),
                "truncated": True,
            }
        return {
            "type": type(value).__name__,
            "length": len(value),
            "items": [
                _extract_value_for_dump(
                    item, f"{key_prefix}__{i}", tensors, graph_capture, depth + 1
                )
                for i, item in enumerate(value)
            ],
            "truncated": False,
        }

    if isinstance(value, dict):
        if depth >= 8:
            return {
                "type": "dict",
                "length": len(value),
                "truncated": True,
            }
        items = []
        for i, (k, v) in enumerate(value.items()):
            items.append(
                {
                    "key": _extract_value_for_dump(
                        k, f"{key_prefix}__key_{i}", tensors, graph_capture, depth + 1
                    ),
                    "value": _extract_value_for_dump(
                        v,
                        f"{key_prefix}__value_{i}",
                        tensors,
                        graph_capture,
                        depth + 1,
                    ),
                }
            )
        return {
            "type": "dict",
            "length": len(value),
            "items": items,
            "truncated": False,
        }

    return _serialize_value(value)


def _extract_output_tensors(result, graph_capture):
    """Use one tensor-key encoding for output serialization and replay."""
    tensors, metadata = {}, {}
    if isinstance(result, torch.Tensor):
        tensors["result"] = _stage_tensor_for_dump(result, graph_capture)
    elif isinstance(result, tuple):
        for i, item in enumerate(result):
            key = f"result_{i}"
            if isinstance(item, torch.Tensor):
                tensors[key] = _stage_tensor_for_dump(item, graph_capture)
            else:
                metadata[key] = _extract_value_for_dump(
                    item, key, tensors, graph_capture
                )
    else:
        metadata["result"] = _extract_value_for_dump(
            result, "result", tensors, graph_capture
        )
    return tensors, metadata


def _extract_tensors_and_metadata_common(
    args: tuple, kwargs: dict, graph_capture: bool
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    tensors: Dict[str, torch.Tensor] = {}
    metadata: Dict[str, Any] = {}

    for i, arg in enumerate(args):
        key = f"arg_{i}"
        if isinstance(arg, torch.Tensor):
            tensors[key] = _stage_tensor_for_dump(arg, graph_capture)
        else:
            metadata[key] = _extract_value_for_dump(arg, key, tensors, graph_capture)

    for key, value in kwargs.items():
        kwarg_key = f"kwarg_{key}"
        if isinstance(value, torch.Tensor):
            tensors[kwarg_key] = _stage_tensor_for_dump(value, graph_capture)
        else:
            metadata[kwarg_key] = _extract_value_for_dump(
                value, kwarg_key, tensors, graph_capture
            )

    return tensors, metadata


def _extract_tensors_and_metadata(
    args: tuple, kwargs: dict
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Extract tensors and non-tensor metadata from function arguments.

    Tensors are moved to CPU but preserve their stride/contiguity information.

    Returns
    -------
    tensors : Dict[str, torch.Tensor]
        Dictionary of tensor arguments with keys like "arg_0", "kwarg_name"
        All tensors are on CPU with original stride preserved.
    metadata : Dict[str, Any]
        Dictionary of non-tensor arguments (serializable to JSON)
    """
    return _extract_tensors_and_metadata_common(args, kwargs, graph_capture=False)


def _is_current_stream_capturing() -> bool:
    """Return True iff the current CUDA stream is in graph-capture mode."""
    if not hasattr(torch.cuda, "is_current_stream_capturing"):
        return False
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _extract_tensors_and_metadata_graph_refs(
    args: tuple, kwargs: dict
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Extract tensor references for CUDA graph deferred dumps.

    Do not insert D2H copies into the graph being captured. Some inference
    graphs, including sglang decode graphs, can be invalidated by those extra
    memcpy nodes. The replay hook synchronizes after replay and materializes
    these tensor references to CPU immediately before writing snapshots.
    """
    return _extract_tensors_and_metadata_common(args, kwargs, graph_capture=True)


def _mutated_input_keys(func, args, kwargs, tensors):
    names = getattr(func, "_flashinfer_mutates_args", ())
    if not names:
        return []
    signature = inspect.signature(func)
    signature.bind(*args, **kwargs)
    parameters = list(signature.parameters)
    prefixes = []
    for name in names:
        if name not in signature.parameters:
            raise ValueError(
                f"Graph snapshots require a named mutated argument, got {name!r}"
            )
        if name in kwargs:
            prefixes.append(f"kwarg_{name}")
        elif parameters.index(name) < len(args):
            prefixes.append(f"arg_{parameters.index(name)}")
    return [
        key
        for key in tensors
        if any(key == prefix or key.startswith(prefix + "__") for prefix in prefixes)
    ]


def _graph_tensor_plan(tensors, snapshot_keys):
    """Plan bounded storage copies using metadata only, before size admission."""
    groups = {}
    for key, tensor in tensors.items():
        storage = tensor.untyped_storage()
        groups.setdefault((tensor.device, storage._cdata), []).append((key, tensor))
    plan = []
    for items in groups.values():
        copy = any(key in snapshot_keys for key, _ in items)
        # A read-only tensor that is not dumped and has no alias in this call is
        # left on the reference path; its layout must not veto the whole dump.
        if not copy and len(items) == 1:
            continue
        for _, tensor in items:
            if tensor.layout != torch.strided or tensor.is_conj() or tensor.is_neg():
                raise ValueError(
                    "Graph snapshots support dense strided tensors without conjugate/negative views"
                )
            # PyTorch's overlap status 2 means "too hard", not non-overlapping.
            # Prove disjoint strides using metadata only, including sliced views.
            # Conservatively reject layouts this sufficient condition cannot prove.
            required_span = 1
            if tensor.numel():
                for stride, size in sorted(
                    (s, n)
                    for n, s in zip(tensor.shape, tensor.stride(), strict=True)
                    if n > 1
                ):
                    if stride < required_span:
                        raise ValueError(
                            "Graph snapshots require provably non-overlapping tensor views"
                        )
                    required_span += (size - 1) * stride
        first = items[0][1]
        if any(t.dtype != first.dtype for _, t in items):
            raise ValueError(
                "Graph snapshots do not support mixed-dtype storage aliases"
            )
        start = min(t.storage_offset() for _, t in items)
        end = max(
            t.storage_offset()
            + (1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True)))
            if t.numel()
            else t.storage_offset()
            for _, t in items
        )
        plan.append((items, start, end - start, copy))
    return plan


def _stage_graph_tensor_plan(tensors, plan):
    """Copies here become graph nodes, refreshing the same buffers each replay."""
    staged = {key: tensor.detach() for key, tensor in tensors.items()}
    aliases = {}
    for index, (items, start, span, copy) in enumerate(plan):
        first = items[0][1].detach()
        base_key = f"_snapshot_storage_{index}"
        while base_key in staged:
            base_key = "_" + base_key
        if copy:
            # Zero gaps so a strided view cannot dump unrelated storage bytes.
            base = torch.zeros(span, dtype=first.dtype, device=first.device)
        else:
            base = first.as_strided((span,), (1,), start)
        staged[base_key] = base
        identities = {}
        for key, tensor in items:
            object_key = identities.setdefault(id(tensor), key)
            offset = tensor.storage_offset() - start
            # as_strided takes an absolute offset, including a read-only base's start.
            view = base.as_strided(
                tensor.shape, tensor.stride(), base.storage_offset() + offset
            )
            if copy:
                view.copy_(tensor.detach())
            staged[key] = view
            aliases[key] = {
                "base": base_key,
                "shape": list(tensor.shape),
                "stride": list(tensor.stride()),
                "storage_offset": offset,
                "original_storage_offset": tensor.storage_offset(),
                "object_key": object_key,
            }
    return staged, aliases


def _restore_tensor_aliases(tensors, aliases):
    views = {}
    for key, view in aliases.items():
        # Older dumps have no object-identity evidence; do not infer identity
        # from equal shape/stride/offset alone.
        identity = view.get("object_key", key)
        if identity not in views:
            views[identity] = tensors[view["base"]].as_strided(
                view["shape"], view["stride"], view["storage_offset"]
            )
        tensors[key] = views[identity]


# ---------------------------------------------------------------------------
# Pending graph-capture dumps registry
# ---------------------------------------------------------------------------
# Each entry holds tensor references for a captured dump and the disk locations
# that flush_graph_dumps() should write them to. The replay hook materializes
# the current tensor values after each graph replay.
_PENDING_GRAPH_DUMPS: List[Dict[str, Any]] = []
_GRAPH_DUMP_FLUSH_COUNTER: Dict[str, int] = {}


def _materialize_dump_tensors(
    tensors: Dict[str, torch.Tensor],
    aliases: Optional[dict] = None,
) -> Dict[str, torch.Tensor]:
    """Snapshot tensors to CPU for writing outside CUDA graph capture."""
    aliases = aliases or {}
    backing_keys = {view["base"] for view in aliases.values()}
    materialized = {}
    for key, tensor in tensors.items():
        if key in backing_keys:
            continue
        if tensor.is_cuda:
            materialized[key] = tensor.detach().cpu()
        else:
            materialized[key] = tensor.detach().clone()
    # Read-only aliases retain references during capture. Copy only the logical
    # views at flush, never the unrelated bytes between them in their allocation.
    for key in backing_keys:
        materialized[key] = torch.zeros(
            tensors[key].shape, dtype=tensors[key].dtype, device="cpu"
        )
    for key, view in aliases.items():
        materialized[view["base"]].as_strided(
            view["shape"], view["stride"], view["storage_offset"]
        ).copy_(materialized[key])
    return materialized


def _save_dump_tensors(
    tensors: Dict[str, torch.Tensor],
    tensor_format: str,
    out_dir: Path,
    kind: str,
    aliases: Optional[dict] = None,
) -> None:
    """Write one inputs/outputs tensor group to *out_dir*."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = _materialize_dump_tensors(tensors, aliases)
    if tensor_format == "safetensors":
        from safetensors.torch import save_file  # noqa: PLC0415

        save_file(
            {k: v.contiguous() for k, v in tensors.items()},
            str(out_dir / f"{kind}.safetensors"),
        )
    else:
        torch.save(tensors, out_dir / f"{kind}.pt")


def _dump_function_inputs(
    func: Callable,
    func_name: str,
    args: tuple,
    kwargs: dict,
    self_id: Optional[int] = None,
) -> Optional[str]:
    """
    Dump function inputs to disk BEFORE execution (crash-safe).

    This function:
    1. Extracts tensors and metadata from inputs
    2. Creates a timestamped directory
    3. Saves inputs.pt and partial metadata.json
    4. Tracks cumulative size and count limits

    Parameters
    ----------
    func : Callable
        The function being called
    func_name : str
        Name of the function
    args : tuple
        Positional arguments
    kwargs : dict
        Keyword arguments
    self_id : Optional[int]
        The id() of the 'self' object if this is a method call

    Returns
    -------
    Optional[str]
        Path to the dump directory, or None if dump was skipped
    """
    global _dump_count, _dump_total_size_bytes

    # Check include/exclude filters first (before any work is done).
    # Do not log here: at FLASHINFER_LOGLEVEL>=10 the logger sits at
    # DEBUG, and emitting one line per filtered call (every gemm /
    # rmsnorm / etc in a long inference run) saturates stderr — observed
    # ~325k log lines/sec dropping decode throughput by ~30x under
    # cuda-graph replay.
    if not _should_dump_function(func_name):
        return None

    if _dump_count >= _DUMP_MAX_COUNT:
        _logger.warning(
            f"Dump limit reached ({_DUMP_MAX_COUNT} dumps). Skipping dump for {func_name}. "
            f"Increase FLASHINFER_DUMP_MAX_COUNT if needed."
        )
        return None

    # During capture, plain ``.cpu()`` would synchronize the captured stream and
    # captured D2H copies can invalidate some inference graphs. Hold tensor
    # references instead; the replay hook materializes them to CPU after replay.
    # In eager mode keep the legacy ``.cpu()`` path so original CUDA strides are
    # recorded faithfully, matching pre-PR behavior.
    is_capturing = _is_current_stream_capturing()
    if is_capturing or _DUMP_GRAPH_SNAPSHOTS:
        input_tensors, input_metadata = _extract_tensors_and_metadata_graph_refs(
            args, kwargs
        )
    else:
        input_tensors, input_metadata = _extract_tensors_and_metadata(args, kwargs)

    try:
        snapshot_mode = _DUMP_GRAPH_SNAPSHOTS
        mutated_keys = (
            _mutated_input_keys(func, args, kwargs, input_tensors)
            if snapshot_mode
            else []
        )
        plan = _graph_tensor_plan(input_tensors, mutated_keys) if snapshot_mode else []
        # Get call counter for this function
        if func_name not in _dump_call_counter:
            _dump_call_counter[func_name] = 0
        _dump_call_counter[func_name] += 1
        call_seq = _dump_call_counter[func_name]

        # Create dump directory structure
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[
            :-3
        ]  # Include milliseconds
        pid = os.getpid()
        dump_name = f"{timestamp}_pid{pid}_{func_name}_call{call_seq:04d}"
        dump_dir = Path(_DUMP_DIR) / dump_name
        dump_dir.mkdir(parents=True, exist_ok=True)

        # Calculate input size
        input_size = sum(_get_tensor_size_bytes(t) for t in input_tensors.values())
        input_size += sum(
            span * items[0][1].element_size() for items, _, span, _ in plan
        )

        # Check size limit (conservative check - only inputs for now)
        max_size_bytes = _DUMP_MAX_SIZE_GB * 1024 * 1024 * 1024
        if _dump_total_size_bytes + input_size > max_size_bytes:
            _logger.warning(
                f"Dump size limit reached ({_DUMP_MAX_SIZE_GB} GB). Skipping dump for {func_name}. "
                f"Increase FLASHINFER_DUMP_MAX_SIZE_GB if needed."
            )
            # Clean up empty directory
            dump_dir.rmdir()
            return None

        input_aliases = {}
        if snapshot_mode:
            input_tensors, input_aliases = _stage_graph_tensor_plan(input_tensors, plan)
            if not is_capturing:
                input_tensors = _materialize_dump_tensors(input_tensors, input_aliases)

        # Save input tensors. During graph capture, defer the write: the
        # replay hook snapshots the held tensor references after every replay.
        if input_tensors and not is_capturing:
            # Ensure CUDA-to-CPU copies are complete before torch.save reads
            # the host tensors.
            if torch.cuda.is_available() and any(
                isinstance(v, torch.Tensor) for v in input_tensors.values()
            ):
                torch.cuda.synchronize()
            if _DUMP_SAFETENSORS:
                # SafeTensors format: faster, no pickle, but loses stride/contiguity
                try:
                    from safetensors.torch import save_file

                    # safetensors requires contiguous tensors
                    tensors_contiguous = {
                        k: v.contiguous() for k, v in input_tensors.items()
                    }
                    save_file(tensors_contiguous, str(dump_dir / "inputs.safetensors"))
                except ImportError:
                    _logger.error(
                        "safetensors package not installed. "
                        "Install with: pip install safetensors"
                    )
                    raise
            else:
                # torch.save format: preserves stride/contiguity
                torch.save(input_tensors, dump_dir / "inputs.pt")

        # Create partial metadata (inputs only, outputs will be added later)
        metadata: Dict[str, Any] = {
            "function_name": func_name,
            "module": func.__module__ if hasattr(func, "__module__") else "<unknown>",
            "call_sequence": call_seq,
            "timestamp": timestamp,
            "process_id": os.getpid(),
            "input_metadata": input_metadata,
            "output_metadata": {},  # Placeholder, will be updated after execution
            "tensor_info": {
                "input_tensor_keys": list(input_tensors.keys()),
                "output_tensor_keys": [],  # Placeholder, will be updated after execution
                "input_size_bytes": input_size,
                "input_size_mb": input_size / (1024 * 1024),
            },
            "tensor_details": {},  # Detailed shape/dtype/stride info for reconstruction
            "tensor_format": "safetensors" if _DUMP_SAFETENSORS else "torch",
            "function_signature": str(inspect.signature(func))
            if hasattr(inspect, "signature")
            else "<unavailable>",
            "versions": {
                "torch": torch.__version__,
                "python": sys.version,
            },
            "execution_status": (
                "graph_capture_pending_flush" if is_capturing else "inputs_saved"
            ),
            "graph_capture": is_capturing,
        }
        if snapshot_mode:
            metadata["graph_snapshots"] = True
            metadata["mutated_input_keys"] = mutated_keys
            metadata["input_tensor_aliases"] = input_aliases
            metadata["mutated_outputs"] = {
                f"mutated_input__{key}": key for key in mutated_keys
            }

        # Add self_id to metadata if it is a class method call
        if self_id is not None:
            metadata["self_id"] = self_id

        # Add tensor details for random generation fallback
        for key, tensor in input_tensors.items():
            metadata["tensor_details"][key] = {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "stride": list(tensor.stride()),
                "device": str(tensor.device),
            }

        # Try to get FlashInfer version
        try:
            from .version import __version__ as flashinfer_version

            metadata["versions"]["flashinfer"] = flashinfer_version  # type: ignore[index]
        except Exception:
            metadata["versions"]["flashinfer"] = "<unavailable>"  # type: ignore[index]

        # Add dump_dir to metadata for central session.jsonl reference
        metadata["dump_dir"] = str(dump_dir)

        # Save metadata to per-dump JSONL (first line: inputs_saved)
        _append_to_jsonl(dump_dir / "metadata.jsonl", metadata)

        # Append to central session.jsonl for quick scanning
        session_jsonl_path = Path(_DUMP_DIR) / "session.jsonl"
        _append_to_jsonl(session_jsonl_path, metadata)

        # Update global tracking (only input size for now)
        _dump_count += 1
        _dump_total_size_bytes += input_size

        # If we deferred the write, hold tensor references in the registry so
        # flush_graph_dumps() knows where to snapshot them after replay.
        if is_capturing and input_tensors:
            _PENDING_GRAPH_DUMPS.append(
                {
                    "dump_dir": str(dump_dir),
                    "kind": "inputs",
                    "tensors": input_tensors,
                    "aliases": input_aliases,
                    "format": "safetensors" if _DUMP_SAFETENSORS else "torch",
                    "func_name": func_name,
                    "graph_id": _current_capture_graph_id(),
                }
            )

        _logger.debug(
            f"Dumped inputs to: {dump_dir} "
            f"(size: {input_size / (1024 * 1024):.2f} MB, "
            f"total: {_dump_count}/{_DUMP_MAX_COUNT} dumps"
            f"{', graph-deferred' if is_capturing else ''})"
        )

        return str(dump_dir)

    except Exception as e:
        _logger.error(f"Failed to dump function call {func_name}: {e}")
        import traceback

        _logger.error(traceback.format_exc())
        return None


def _dump_function_outputs(
    dump_dir: str, result: Any, *, args: tuple = (), kwargs: Optional[dict] = None
) -> None:
    """
    Add function outputs to an existing dump directory (crash-safe).

    This function is called AFTER successful execution to append outputs
    to the dump that was created before execution.

    Parameters
    ----------
    dump_dir : str
        Path to the dump directory created by _dump_function_inputs
    result : Any
        Function return value
    """
    global _dump_total_size_bytes

    try:
        dump_path = Path(dump_dir)
        if not dump_path.exists():
            _logger.error(f"Dump directory not found: {dump_dir}")
            return

        is_capturing = _is_current_stream_capturing()
        metadata_jsonl_path = dump_path / "metadata.jsonl"
        metadata = _read_jsonl_last_record(metadata_jsonl_path)
        snapshot_mode = bool(metadata and metadata.get("graph_snapshots"))

        # Extract tensors and metadata from outputs.
        # During capture, hold tensor references instead of adding D2H copies
        # to the captured graph. The replay hook materializes them after replay.
        # In eager mode use plain ``.cpu()`` so original CUDA strides are
        # preserved (matches the input path and the pre-PR behavior).
        def _stage_for_dump(t: torch.Tensor, key: str) -> torch.Tensor:
            return _stage_tensor_for_dump(t, is_capturing)

        output_tensors, output_metadata = _extract_output_tensors(
            result, is_capturing or snapshot_mode
        )

        if snapshot_mode:
            assert metadata is not None
            current_inputs, _ = _extract_tensors_and_metadata_graph_refs(
                args, kwargs or {}
            )
            for output_key, input_key in metadata.get("mutated_outputs", {}).items():
                output_tensors[output_key] = _stage_for_dump(
                    current_inputs[input_key], output_key
                )
        plan = (
            _graph_tensor_plan(output_tensors, output_tensors.keys())
            if snapshot_mode and is_capturing
            else []
        )

        # Calculate output size
        output_size = sum(_get_tensor_size_bytes(t) for t in output_tensors.values())
        output_size += sum(
            span * items[0][1].element_size() for items, _, span, _ in plan
        )
        if (
            snapshot_mode
            and _dump_total_size_bytes + output_size > _DUMP_MAX_SIZE_GB * 1024**3
        ):
            raise ValueError(
                "Graph output snapshot exceeds FLASHINFER_DUMP_MAX_SIZE_GB"
            )
        output_aliases = {}
        if snapshot_mode:
            output_tensors, output_aliases = _stage_graph_tensor_plan(
                output_tensors, plan
            )
            if not is_capturing:
                output_tensors = _materialize_dump_tensors(
                    output_tensors, output_aliases
                )

        # Save output tensors. During graph capture we hold tensor references
        # in the registry; flush_graph_dumps() materializes them on demand so
        # each replay's actual outputs land on disk.
        if output_tensors and not is_capturing:
            if torch.cuda.is_available() and any(
                isinstance(v, torch.Tensor) for v in output_tensors.values()
            ):
                torch.cuda.synchronize()
            if _DUMP_SAFETENSORS:
                # SafeTensors format: faster, no pickle, but loses stride/contiguity
                from safetensors.torch import save_file

                tensors_contiguous = {
                    k: v.contiguous() for k, v in output_tensors.items()
                }
                save_file(tensors_contiguous, str(dump_path / "outputs.safetensors"))
            else:
                # torch.save format: preserves stride/contiguity
                torch.save(output_tensors, dump_path / "outputs.pt")

        # Load existing metadata from JSONL (last record) and update it
        if metadata is not None:
            if snapshot_mode:
                metadata["output_tensor_aliases"] = output_aliases
            # Update with output information
            metadata["output_metadata"] = output_metadata
            metadata["tensor_info"]["output_tensor_keys"] = list(output_tensors.keys())
            metadata["tensor_info"]["output_size_bytes"] = output_size
            metadata["tensor_info"]["output_size_mb"] = output_size / (1024 * 1024)
            metadata["tensor_info"]["total_size_bytes"] = (
                metadata["tensor_info"]["input_size_bytes"] + output_size
            )
            metadata["tensor_info"]["total_size_mb"] = metadata["tensor_info"][
                "total_size_bytes"
            ] / (1024 * 1024)
            metadata["execution_status"] = (
                "graph_capture_pending_flush" if is_capturing else "completed"
            )

            # Add output tensor details
            if "tensor_details" not in metadata:
                metadata["tensor_details"] = {}
            for key, tensor in output_tensors.items():
                metadata["tensor_details"][key] = {
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "stride": list(tensor.stride()),
                    "device": str(tensor.device),
                }

            # Append completion record to per-dump JSONL
            _append_to_jsonl(metadata_jsonl_path, metadata)

            # Append completion record to central session.jsonl
            session_jsonl_path = Path(_DUMP_DIR) / "session.jsonl"
            _append_to_jsonl(session_jsonl_path, metadata)

            # Update global size tracking
            _dump_total_size_bytes += output_size

            # Register the captured output tensors so flush_graph_dumps()
            # writes them on demand alongside the inputs.
            if is_capturing and (output_tensors or snapshot_mode):
                _PENDING_GRAPH_DUMPS.append(
                    {
                        "dump_dir": str(dump_path),
                        "kind": "outputs",
                        "tensors": output_tensors,
                        "aliases": output_aliases,
                        "format": "safetensors" if _DUMP_SAFETENSORS else "torch",
                        "func_name": metadata.get("function_name", "<unknown>"),
                        "graph_id": _current_capture_graph_id(),
                    }
                )

            _logger.debug(
                f"Dumped outputs to: {dump_dir} "
                f"(output size: {output_size / (1024 * 1024):.2f} MB, "
                f"total dump size: {metadata['tensor_info']['total_size_mb']:.2f} MB"
                f"{', graph-deferred' if is_capturing else ''})"
            )
        else:
            _logger.error(f"metadata.jsonl not found or empty in {dump_dir}")

    except Exception as e:
        _logger.error(f"Failed to dump outputs to {dump_dir}: {e}")
        import traceback

        _logger.error(traceback.format_exc())


def flush_graph_dumps(synchronize: bool = True) -> int:
    """Write CUDA-graph-deferred level-10 dumps to disk.

    When ``FLASHINFER_LOGLEVEL=10`` is active inside ``torch.cuda.graph(...)``,
    each ``@flashinfer_api`` call records input/output tensor references instead
    of writing immediately or inserting D2H copies into the captured graph.
    After ``g.replay()`` completes, calling this function materializes current
    tensor values to CPU and serializes them to two places:

    1. ``inputs.pt``/``outputs.pt`` (or the safetensors equivalents) in the
       original dump directory, for backwards compatibility. These files
       always reflect the most recent flush.
    2. ``graph_flushes/flush_XXXX/`` under the original dump directory. These
       immutable snapshots preserve every explicit flush, so callers can keep
       every replay by calling ``flush_graph_dumps()`` after every replay.

    Parameters
    ----------
    synchronize : bool, default True
        Synchronize the current stream first to ensure the most recent
        ``g.replay()`` has completed before materializing tensors. Set to
        ``False`` only if you've already synchronized externally.

    Returns
    -------
    int
        Number of dump entries flushed (one per inputs/outputs section per
        captured API call still in the registry).

    Notes
    -----
    Tensor references stay in the registry across calls so subsequent replays
    can be materialized. If you only rely on the process-exit auto flush, only
    the last replay can be recovered because earlier replay values have already
    been overwritten in the graph's static buffers. Use :func:`clear_graph_dumps`
    to drop the registry once you are done replaying the graph.
    """
    return _flush_graph_dumps(synchronize=synchronize)


def _flush_graph_dumps(synchronize: bool = True, graph_id: Optional[int] = None) -> int:
    """Implementation for public and graph-scoped dump flushing."""
    entries = [
        entry
        for entry in _PENDING_GRAPH_DUMPS
        if graph_id is None or entry.get("graph_id") == graph_id
    ]
    if not entries:
        return 0

    if synchronize and torch.cuda.is_available():
        torch.cuda.synchronize()

    flush_indices: Dict[str, int] = {}
    for entry in entries:
        dump_dir = entry.get("dump_dir")
        if dump_dir and dump_dir not in flush_indices:
            flush_index = _GRAPH_DUMP_FLUSH_COUNTER.get(dump_dir, 0) + 1
            _GRAPH_DUMP_FLUSH_COUNTER[dump_dir] = flush_index
            flush_indices[dump_dir] = flush_index

    flushed = 0
    for entry in entries:
        try:
            dump_path = Path(entry["dump_dir"])
            tensors = entry["tensors"]
            kind = entry["kind"]
            if not tensors and kind != "outputs":
                continue
            # Self-heal: re-create the dump dir if a caller wiped it
            # between capture-time registration (which mkdir'd it) and
            # flush time. Common pattern: wipe FLASHINFER_DUMP_DIR after
            # the server-ready / pre-driver warmup phase to drop
            # eager-mode warmup dumps; the captured tensor refs in this
            # registry are unrelated to the on-disk dir state and we still
            # want their next flush to succeed.
            dump_path.mkdir(parents=True, exist_ok=True)
            flush_index = flush_indices.get(entry["dump_dir"], 0)
            snapshot_dir = dump_path / "graph_flushes" / f"flush_{flush_index:04d}"

            # Latest files are kept for backwards compatibility with replay
            # tooling that expects inputs.pt/outputs.pt directly under the
            # dump directory. Snapshot files preserve every explicit flush.
            _save_dump_tensors(
                tensors, entry["format"], dump_path, kind, entry.get("aliases")
            )
            _save_dump_tensors(
                tensors, entry["format"], snapshot_dir, kind, entry.get("aliases")
            )
            flushed += 1
            # Promote the JSONL record from the pending state to a terminal
            # one. Consumers that filter by ``execution_status == "completed"``
            # would otherwise see flushed dumps as stuck in
            # ``graph_capture_pending_flush`` forever.
            try:
                meta_path = dump_path / "metadata.jsonl"
                last = _read_jsonl_last_record(meta_path) or {}
                last["execution_status"] = (
                    "completed" if kind == "outputs" else "inputs_saved"
                )
                last["graph_capture_flushed"] = True
                last["graph_capture_flush_index"] = flush_index
                last["graph_capture_snapshot_dir"] = str(snapshot_dir)
                _append_to_jsonl(meta_path, last)
                _append_to_jsonl(Path(_DUMP_DIR) / "session.jsonl", last)

                snapshot_meta = dict(last)
                snapshot_meta["dump_dir"] = str(snapshot_dir)
                snapshot_meta["graph_capture_base_dump_dir"] = str(dump_path)
                _append_to_jsonl(snapshot_dir / "metadata.jsonl", snapshot_meta)
                _append_to_jsonl(Path(_DUMP_DIR) / "session.jsonl", snapshot_meta)
            except Exception as meta_exc:
                _logger.debug(
                    f"flush_graph_dumps: status update skipped for "
                    f"{entry.get('dump_dir', '?')}: {meta_exc}"
                )
        except Exception as exc:
            _logger.error(
                f"flush_graph_dumps: failed to write {entry.get('kind', '?')} "
                f"for {entry.get('func_name', '?')} at "
                f"{entry.get('dump_dir', '?')}: {exc}"
            )
    return flushed


def clear_graph_dumps() -> int:
    """Drop all entries from the graph-capture deferred-write registry.

    Returns the number of pending entries removed.

    Note
    ----
    Only the deferred-write registry (``_PENDING_GRAPH_DUMPS``) and per-dump
    flush counters are cleared. Captured graph tensors themselves are owned by
    PyTorch and remain alive according to the graph/application lifetime.
    """
    n = len(_PENDING_GRAPH_DUMPS)
    _PENDING_GRAPH_DUMPS.clear()
    _GRAPH_DUMP_FLUSH_COUNTER.clear()
    return n


def _reconstruct_value(
    value: Any, tensor_lookup: Optional[Dict[str, torch.Tensor]] = None
) -> Any:
    """
    Reconstruct special types from metadata format.

    Handles:
    - torch.dtype objects
    - enum.Enum objects (future)
    - Other serialized types
    """
    if isinstance(value, dict):
        value_type = value.get("type")

        if value_type == "torch.Tensor":
            tensor_key = value.get("tensor_key")
            if tensor_key is not None and tensor_lookup is not None:
                tensor = tensor_lookup.get(tensor_key)
                if tensor is not None:
                    return tensor
            return value

        if value_type == "torch.dtype":
            # Reconstruct torch.dtype from string
            dtype_str = value.get("value", "")
            # Parse strings like "torch.bfloat16", "torch.float16", etc.
            dtype_name = dtype_str.replace("torch.", "")
            try:
                return getattr(torch, dtype_name)
            except AttributeError:
                _logger.warning(f"Could not reconstruct dtype: {dtype_str}")
                return value

        if value_type == "tuple" and "items" in value:
            return tuple(
                _reconstruct_value(item, tensor_lookup)
                for item in value.get("items", [])
            )

        if value_type == "list" and "items" in value:
            return [
                _reconstruct_value(item, tensor_lookup)
                for item in value.get("items", [])
            ]

        if value_type == "dict" and "items" in value:
            return {
                _reconstruct_value(item.get("key"), tensor_lookup): _reconstruct_value(
                    item.get("value"), tensor_lookup
                )
                for item in value.get("items", [])
            }

        # For other dict types, return as-is.
        return value

    return value


def _resolve_function(module_name: str, function_name: str) -> Optional[Callable]:
    """Resolve a function from module name and function name."""
    try:
        module = importlib.import_module(module_name)
        # Handle nested function names (e.g. Class.method)
        parts = function_name.split(".")
        obj: Any = module
        for part in parts:
            obj = getattr(obj, part)
        if not callable(obj):
            return None
        return obj
    except Exception as e:
        _logger.warning(
            f"Could not resolve function {module_name}.{function_name}: {e}"
        )
        return None


def _compare_results(
    actual: Any, expected: Any, rtol: float = 1e-3, atol: float = 1e-3
) -> bool:
    """Recursively compare execution results."""
    # torch.Tensor comparison
    if isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
        # Check shape
        if actual.shape != expected.shape:
            _logger.warning(
                f"Shape mismatch: actual {actual.shape} vs expected {expected.shape}"
            )
            return False
        # Check dtype
        if actual.dtype != expected.dtype:
            _logger.warning(
                f"Dtype mismatch: actual {actual.dtype} vs expected {expected.dtype}"
            )
            return False

        # Check values; apply relative and absolute tolerance.
        if not torch.allclose(actual, expected, rtol=rtol, atol=atol):
            diff = (actual - expected).abs().max().item()
            _logger.warning(f"Value mismatch: max diff {diff}")
            return False
        return True

    # list/tuple comparison
    elif isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            _logger.warning(
                f"Length mismatch: actual {len(actual)} vs expected {len(expected)}"
            )
            return False
        return all(
            _compare_results(a, e, rtol, atol)
            for a, e in zip(actual, expected, strict=True)
        )

    # dict comparison
    elif isinstance(actual, dict) and isinstance(expected, dict):
        if actual.keys() != expected.keys():
            _logger.warning(
                f"Key mismatch: actual {actual.keys()} vs expected {expected.keys()}"
            )
            return False
        return all(_compare_results(actual[k], expected[k], rtol, atol) for k in actual)

    # fallback for other types (including None). Just do a naive comparison.
    else:
        if actual != expected:
            _logger.warning(f"Value mismatch: actual {actual} vs expected {expected}")
            return False
        return True


def replay_from_dump(
    dump_dir: str,
    compare_outputs: bool = False,
    device: str = "cuda",
    run: bool = False,
    object_registry: Optional[Dict[Tuple[int, int], Any]] = None,
) -> Any:
    """
    Replay a function call from a dumped directory.

    This function:
    1. Loads metadata.jsonl to get function info
    2. Loads inputs.pt to get input tensors
    3. Moves tensors to specified device (default: cuda)
    4. Reconstructs the function call
    5. Optionally executes the function (if run=True)
    6. Optionally compares with saved outputs

    Parameters
    ----------
    dump_dir : str
        Path to the dump directory
    compare_outputs : bool
        If True, load and compare with saved outputs
    device : str
        Target device for tensors. Options:
        - "cuda" (default): Load to cuda:0
        - "cpu": Load to CPU
        - "cuda:N": Load to specific CUDA device
    run : bool
        If True, try to resolve and execute the function
    object_registry : Optional[Dict[Tuple[int, int], Any]]
        Registry of stateful objects mapped by (process_id, self_id) tuple.
        This composite key ensures objects from different processes don't collide
        in multi-GPU environments where different processes may have objects
        at the same memory address.

    Returns
    -------
    result : dict
        Dictionary containing:
        - 'args': Positional arguments (tensors on specified device)
        - 'kwargs': Keyword arguments (tensors on specified device)
        - 'metadata': Full metadata
        - 'execution_result': Result of execution (if run=True)
        - 'comparison_match': Boolean indicating if result matched expected (if run=True and compare_outputs=True)
        If compare_outputs=True, also includes:
        - 'expected_tensors': Expected output tensors
        - 'expected_metadata': Expected output metadata
    """
    dump_path = Path(dump_dir)
    if not dump_path.exists():
        raise FileNotFoundError(f"Dump directory not found: {dump_dir}")

    # Load metadata from JSONL (last record has most complete state)
    metadata_jsonl_path = dump_path / "metadata.jsonl"
    if not metadata_jsonl_path.exists():
        raise FileNotFoundError(f"metadata.jsonl not found in {dump_dir}")

    metadata = _read_jsonl_last_record(metadata_jsonl_path)
    if metadata is None:
        raise ValueError(f"metadata.jsonl is empty in {dump_dir}")

    func_name = metadata["function_name"]

    # Load input tensors - auto-detect format (torch.save or safetensors)
    inputs_pt_path = dump_path / "inputs.pt"
    inputs_safetensors_path = dump_path / "inputs.safetensors"

    if inputs_pt_path.exists():
        input_tensors = torch.load(str(inputs_pt_path), map_location="cpu")
    elif inputs_safetensors_path.exists():
        try:
            from safetensors.torch import load_file

            input_tensors = load_file(str(inputs_safetensors_path), device="cpu")
        except ImportError:
            raise ImportError(
                "Dump was saved with safetensors but package not installed. "
                "Install with: pip install safetensors"
            ) from None
    else:
        raise FileNotFoundError(
            f"Neither inputs.pt nor inputs.safetensors found in {dump_dir}"
        )

    # Move tensors to specified device
    for key, tensor in input_tensors.items():
        input_tensors[key] = tensor.to(device)
    _restore_tensor_aliases(input_tensors, metadata.get("input_tensor_aliases", {}))

    # Reconstruct args and kwargs
    args = []
    kwargs = {}
    input_metadata = metadata.get("input_metadata", {})

    # Get max arg index from both tensors and metadata
    max_arg_idx = -1

    for key in input_tensors.keys():
        if key.startswith("arg_"):
            idx = int(key.split("_")[1])
            max_arg_idx = max(max_arg_idx, idx)

    for key in input_metadata.keys():
        if key.startswith("arg_"):
            idx = int(key.split("_")[1])
            max_arg_idx = max(max_arg_idx, idx)

    # Reconstruct positional args in order so that we can replay
    # the function call exactly as it was logged.
    for i in range(max_arg_idx + 1):
        key = f"arg_{i}"
        if key in input_tensors:
            args.append(input_tensors[key])
        elif key in input_metadata:
            args.append(_reconstruct_value(input_metadata[key], input_tensors))
        else:
            # Should not happen if dump is consistent, but safeguard
            _logger.warning(f"Missing argument {i} in dump.")
            args.append(None)

    # Add keyword arguments. Here the ordering is not important.
    for key in input_tensors.keys():
        if key.startswith("kwarg_") and "__" not in key:
            kwarg_name = key.replace("kwarg_", "")
            kwargs[kwarg_name] = input_tensors[key]

    for key in input_metadata.keys():
        if key.startswith("kwarg_"):
            kwarg_name = key.replace("kwarg_", "")
            if kwarg_name not in kwargs:  # Don't override tensor kwargs
                kwargs[kwarg_name] = _reconstruct_value(
                    input_metadata[key], input_tensors
                )

    _logger.info(f"Replaying {func_name} from {dump_dir}")
    _logger.info(f"  Args: {len(args)}, Kwargs: {list(kwargs.keys())}")

    result_dict: Dict[str, Any] = {"args": args, "kwargs": kwargs, "metadata": metadata}

    # Load expected outputs if needed - auto-detect format
    expected_outputs = {}
    output_metadata = {}
    if compare_outputs:
        outputs_pt_path = dump_path / "outputs.pt"
        outputs_safetensors_path = dump_path / "outputs.safetensors"

        if outputs_pt_path.exists():
            expected_outputs = torch.load(str(outputs_pt_path), map_location="cpu")
        elif outputs_safetensors_path.exists():
            try:
                from safetensors.torch import load_file

                expected_outputs = load_file(
                    str(outputs_safetensors_path), device="cpu"
                )
            except ImportError:
                raise ImportError(
                    "Dump was saved with safetensors but package not installed. "
                    "Install with: pip install safetensors"
                ) from None

        # Move output tensors to specified device
        for key, tensor in expected_outputs.items():
            expected_outputs[key] = tensor.to(device)
        # Backing buffers are serialization details, not function outputs.
        backing_keys = {
            view["base"] for view in metadata.get("output_tensor_aliases", {}).values()
        }
        expected_outputs = {
            key: tensor
            for key, tensor in expected_outputs.items()
            if key not in backing_keys
        }

        output_metadata = metadata.get("output_metadata", {})
        result_dict["expected_tensors"] = expected_outputs
        result_dict["expected_metadata"] = output_metadata

    if run:
        module_name = metadata.get("module")
        self_id = metadata.get("self_id")
        process_id = metadata.get("process_id")

        func = None
        obj = None

        # Stateful replay logic for class methods calls.
        # Necessary for wrapped classes like BatchDecodeWithPagedKVCacheWrapper.
        # Use (process_id, self_id) as composite key to avoid collisions across processes.
        # In multi-GPU environments, different processes may have objects with the same
        # memory address (self_id), so we need to scope by process_id.
        if self_id is not None:
            registry_key = (process_id, self_id)
            if func_name.endswith(".__init__"):
                # This is a constructor call
                # Resolution: Get the class and instantiate it
                class_name = func_name.split(".")[
                    -2
                ]  # e.g. "Wrapper.__init__" -> "Wrapper"
                cls_obj = _resolve_function(module_name, class_name)
                if cls_obj and callable(cls_obj):
                    # Instantiate: obj = Class(*args[1:], **kwargs)
                    # Note: args[0] is 'self' placeholder in the dump for __init__, skip it
                    real_args = args[1:] if len(args) > 0 else []
                    try:
                        _logger.info(
                            f"Instantiating {class_name} (PID: {process_id}, ID: {self_id})..."
                        )
                        # We need to handle the case where __init__ is called.
                        # The safest way is to just call the class constructor.
                        # We assume the logged args match the constructor args.
                        obj = cls_obj(*real_args, **kwargs)
                        if object_registry is not None:
                            object_registry[registry_key] = obj
                        # __init__ returns None, but effectively we returned the object
                        execution_result = None
                        result_dict["execution_result"] = execution_result

                        # Since we successfully "ran" (instantiated), we can mark it done
                        # But there is no output to compare for __init__ usually (returns None)
                        if compare_outputs:
                            result_dict["comparison_match"] = (
                                True  # Trivial pass for __init__
                            )
                        return result_dict
                    except Exception as e:
                        _logger.error(f"Failed to instantiate {class_name}: {e}")
                        result_dict["execution_error"] = str(e)
                        return result_dict
            else:
                # Instance method call
                if object_registry is not None and registry_key in object_registry:
                    obj = object_registry[registry_key]
                    method_name = func_name.split(".")[-1]
                    if hasattr(obj, method_name):
                        func = getattr(obj, method_name)
                        # args[0] is 'self' placeholder, skip it
                        args = args[1:] if len(args) > 0 else []
                    else:
                        _logger.warning(f"Object {obj} has no method {method_name}")
                else:
                    _logger.warning(
                        f"Object (PID: {process_id}, ID: {self_id}) not found in registry."
                    )

        if func is None:
            func = _resolve_function(module_name, func_name)

        if func:
            try:
                _logger.info(f"Executing {module_name}.{func_name}...")
                execution_result = func(*args, **kwargs)
                result_dict["execution_result"] = execution_result

                if compare_outputs:
                    actual_outputs, _ = _extract_output_tensors(
                        execution_result, graph_capture=True
                    )

                    mutated_outputs = metadata.get("mutated_outputs", {})
                    for output_key, input_key in mutated_outputs.items():
                        actual_outputs[output_key] = input_tensors[input_key]

                    recorded_keys = (
                        set(
                            metadata.get("tensor_info", {}).get(
                                "output_tensor_keys", []
                            )
                        )
                        - backing_keys
                    )
                    if (
                        execution_result is None
                        and not expected_outputs
                        and metadata.get("execution_status") == "completed"
                    ):
                        # An in-place API returning None has no post-call state
                        # unless snapshots were enabled before capture. Report
                        # that distinctly instead of calling it an incomplete dump.
                        result_dict["comparison_match"] = None
                        result_dict["comparison_error"] = (
                            "No post-call state recorded for an in-place call"
                            if metadata.get("graph_snapshots")
                            else "No post-call state recorded for an in-place call; "
                            "enable FLASHINFER_DUMP_GRAPH_SNAPSHOTS to compare"
                        )
                        _logger.info(
                            "Replay comparison skipped: no post-call state was "
                            "recorded for this in-place call."
                        )
                    elif metadata.get(
                        "execution_status"
                    ) != "completed" or recorded_keys != set(expected_outputs):
                        result_dict["comparison_match"] = None
                        result_dict["comparison_error"] = "Output dump is incomplete"
                        _logger.warning(
                            "Replay comparison unavailable: output dump is incomplete."
                        )
                    else:
                        match = set(actual_outputs) == set(expected_outputs)
                        if match and expected_outputs:
                            match = _compare_results(actual_outputs, expected_outputs)
                        result_dict["comparison_match"] = match
                        if match:
                            _logger.info("Replay comparison passed!")
                        else:
                            _logger.warning("Replay comparison FAILED.")

            except Exception as e:
                _logger.error(f"Execution failed: {e}")
                import traceback

                _logger.error(traceback.format_exc())
                result_dict["execution_error"] = str(e)
        else:
            _logger.warning(
                f"Skipping execution: could not resolve {module_name}.{func_name}"
            )
    elif not compare_outputs:
        _logger.warning(
            "Automatic function resolution disabled. "
            "Pass run=True to execute, or manually call function."
        )

    return result_dict


def replay_sequence(root_dir: str, device: str = "cuda") -> list:
    """
    Replay a sequence of API calls from a root dump directory.

    This function iterates through all dump directories in the root directory,
    sorted by timestamp/sequence number, and replays them in order.

    Parameters
    ----------
    root_dir : str
        Path to the root directory containing dump subdirectories
    device : str
        Target device for execution (default: "cuda")

    Returns
    -------
    list
        List of results from replay_from_dump calls
    """
    root_path = Path(root_dir)
    if not root_path.exists():
        raise FileNotFoundError(f"Root dump directory not found: {root_dir}")

    # Find all subdirectories that look like dumps
    # Pattern: YYYYMMDD_HHMMSS_milliseconds_pid<PID>_funcname_callXXXX
    dump_dirs = []
    for item in root_path.iterdir():
        if item.is_dir() and (item / "metadata.jsonl").exists():
            dump_dirs.append(item)

    # Sort by directory name (which starts with timestamp)
    dump_dirs.sort(key=lambda x: x.name)

    results = []
    total = len(dump_dirs)
    _logger.info(f"Found {total} dumps to replay from {root_dir}")

    # Registry for stateful objects (mapped by (process_id, self_id) tuple)
    # This composite key prevents collisions in multi-GPU/multi-process environments
    object_registry: Dict[Tuple[int, int], Any] = {}

    for i, dump_dir in enumerate(dump_dirs):
        _logger.info(f"[{i + 1}/{total}] Replaying {dump_dir.name}...")
        try:
            # We assume that for sequence replay, we want to EXECUTE the calls
            # and assume outputs are not necessarily present or we just want to verify it runs.
            # If outputs are present, we can compare.
            res = replay_from_dump(
                str(dump_dir),
                compare_outputs=True,
                device=device,
                run=True,
                object_registry=object_registry,
            )
            # Add dump_dir to the result for CLI reporting
            res["dump_dir"] = str(dump_dir)
            results.append(res)
        except Exception as e:
            # Let's record error and continue.
            _logger.error(f"Failed to replay {dump_dir.name}: {e}")
            results.append({"error": str(e), "dump_dir": str(dump_dir)})

    return results


def _log_system_info():
    """Log system information once at module initialization."""
    if _API_LOG_LEVEL == 0:
        return

    lines = []
    lines.append("=" * 80)
    lines.append(f"{_get_timestamp()} FlashInfer API Logging - System Information")
    lines.append("=" * 80)

    try:
        # FlashInfer version
        try:
            from .version import __version__ as flashinfer_version

            lines.append(f"FlashInfer version: {flashinfer_version}")
        except Exception:
            lines.append("FlashInfer version: <unavailable>")

        # CUDA toolkit version
        cuda_version = torch.version.cuda
        if cuda_version:
            lines.append(f"CUDA toolkit version: {cuda_version}")
        else:
            lines.append("CUDA toolkit version: <unavailable - CPU-only build?>")

        # cuDNN version
        try:
            if torch.backends.cudnn.is_available():
                cudnn_version = torch.backends.cudnn.version()
                if cudnn_version:
                    lines.append(f"cuDNN version: {cudnn_version}")
                else:
                    lines.append("cuDNN version: <unavailable>")
            else:
                lines.append("cuDNN version: <not available>")
        except Exception as e:
            lines.append(f"cuDNN version: <error: {e}>")

        # GPU information (if CUDA is available)
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            lines.append(f"Number of GPUs: {device_count}")

            # Log information for each GPU
            for i in range(device_count):
                try:
                    gpu_name = torch.cuda.get_device_name(i)
                    capability = torch.cuda.get_device_capability(i)
                    sm_arch = capability[0] * 10 + capability[1]
                    lines.append(f"  GPU {i}: {gpu_name}")
                    lines.append(
                        f"    Compute capability: {capability[0]}.{capability[1]} (SM{sm_arch})"
                    )
                except Exception as e:
                    lines.append(f"  GPU {i}: <error: {e}>")
        else:
            lines.append("CUDA: Not available (CPU-only mode)")

        # PyTorch version
        lines.append(f"PyTorch version: {torch.__version__}")

    except Exception as e:
        lines.append(f"Error gathering system information: {e}")

    lines.append("=" * 80)
    lines.append("")  # Empty line for readability

    _logger.debug("\n".join(lines))


# Log system information once at module load time (if logging is enabled)
_log_system_info()
_warn_dump()


# ---------------------------------------------------------------------------
# CUDA-graph-friendly tensor statistics
# ---------------------------------------------------------------------------
# Inside torch.cuda.graph(...) capture, the usual stats path
# (`tensor.min().item()` etc.) cannot run because `.item()` synchronizes the
# stream. As a fallback we launch a single-block CUDA kernel that does the
# reductions and emits one printf line per tensor; the launch is captured
# into the graph and the printf output appears on every graph replay.
#
# The host side prints a correlation line ("[flashinfer stats] id=N is
# <tensor description>") before launch so users can match the kernel output
# back to the API call/argument that produced it.

# Dtypes the kernel knows how to handle (matches the switch in
# csrc/api_log_stats.cu).
_GPU_STATS_SUPPORTED_DTYPES = frozenset(
    {
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }
)

# Process-wide tensor id counter. Bumped every time a graph-capture line is
# emitted so the host correlation log and the device printf output share an
# id.
_gpu_stats_tensor_id_counter = itertools.count(1)


@functools.cache
def _get_api_log_stats_kernel():
    """Lazily JIT-compile and load the stats kernel.

    Cached: only built/loaded on first use, then reused for the rest of the
    process.  Returns ``None`` if the build fails so callers can fall back to
    the legacy "[statistics skipped]" message instead of crashing.
    """
    try:
        from .jit.api_log_stats import gen_api_log_stats_module  # noqa: PLC0415

        module = gen_api_log_stats_module().build_and_load()
        return module.api_log_print_tensor_stats
    except Exception as exc:
        _logger.warning(
            f"Failed to build api_log_stats kernel; CUDA-graph stats disabled: {exc}"
        )
        return None


# Eagerly warm the stats kernel at import time when level-5+ logging is on.
# Reason: ``_get_api_log_stats_kernel`` is ``@functools.cache``-lazy and runs
# ``gen_api_log_stats_module().build_and_load()`` on first use. If the first
# level-5 stats call happens inside ``torch.cuda.graph(...)`` capture, the
# load triggers ``cuModuleLoadData``, which is a "potentially unsafe" API
# call under ``cudaStreamCaptureModeGlobal`` and aborts the capture with
# ``cudaErrorStreamCaptureUnsupported``. Building eagerly here means the
# kernel handle is already cached by the time any capture region is entered.
# Best-effort — failures are non-fatal because the lazy fallback in
# ``_launch_gpu_stats_kernel`` will surface a contextual warning if needed.
if _API_LOG_LEVEL >= 5:
    try:
        _get_api_log_stats_kernel()
    except Exception as _warm_exc:  # pragma: no cover
        _logger.debug(f"eager warm-up of api_log_stats failed: {_warm_exc}")


def _launch_gpu_stats_kernel(tensor: torch.Tensor) -> Optional[int]:
    """Launch the GPU stats kernel for *tensor*.

    Returns the assigned tensor id on success (so the caller can include it in
    the host-side log line), or ``None`` if the dtype is unsupported, the
    tensor is not contiguous, or the kernel could not be loaded.
    """
    if tensor.dtype not in _GPU_STATS_SUPPORTED_DTYPES:
        return None
    # The kernel does a linear scan via ``data[i]`` — non-contiguous tensors
    # (slices, transposed views) would read incorrect data or run off the
    # end. Skip them; the host log already records the metadata, and adding
    # an in-kernel ``contiguous()`` would allocate during graph capture.
    if not tensor.is_contiguous():
        return None
    fn = _get_api_log_stats_kernel()
    if fn is None:
        return None
    tensor_id = next(_gpu_stats_tensor_id_counter)
    try:
        fn(tensor, tensor_id)
    except Exception as exc:
        _logger.warning(f"api_log_stats kernel launch failed: {exc}")
        return None
    return tensor_id


def _format_value(value: Any, level: int, indent: int = 0) -> str:
    """
    Format a value for logging based on the log level.

    Parameters
    ----------
    value : Any
        The value to format
    level : int
        The logging level (1, 2, or 3)
    indent : int
        The indentation level for nested structures
    Returns
    -------
    str
        Formatted string representation of the value
    """
    indent_str = "  " * indent

    # Handle None
    if value is None:
        return f"{indent_str}None"

    # Handle Enum types
    if isinstance(value, enum.Enum):
        # Show both the name and value of the enum
        return (
            f"{indent_str}{value.__class__.__name__}.{value.name} (value={value.value})"
        )

    # Handle torch.Tensor
    if isinstance(value, torch.Tensor):
        if level == 1:
            return f"{indent_str}Tensor(...)"

        # Level 3+: Show metadata
        lines = [f"{indent_str}Tensor("]
        lines.append(f"{indent_str}  shape={tuple(value.shape)}")
        lines.append(f"{indent_str}  stride={tuple(value.stride())}")
        lines.append(f"{indent_str}  dtype={value.dtype}")
        lines.append(f"{indent_str}  device={value.device}")
        lines.append(f"{indent_str}  requires_grad={value.requires_grad}")
        lines.append(f"{indent_str}  is_contiguous={value.is_contiguous()}")

        # Level 5: Add statistics
        if level >= 5:
            try:
                # Skip statistics if we're in CUDA graph capture mode
                # (operations like .min()/.max()/.mean() cause synchronization issues)
                is_capturing = False
                if value.is_cuda and hasattr(torch.cuda, "is_current_stream_capturing"):
                    with contextlib.suppress(Exception):
                        is_capturing = torch.cuda.is_current_stream_capturing()

                if is_capturing:
                    # Delegate stats to a captured CUDA kernel that prints via
                    # device-side printf during graph replay. The host log
                    # records the correlation id so users can match the lines.
                    tensor_id = _launch_gpu_stats_kernel(value)
                    if tensor_id is not None:
                        lines.append(
                            f"{indent_str}  [stats deferred to GPU kernel: "
                            f"id={tensor_id}; look for "
                            f"'[flashinfer stats] id={tensor_id} ...' in graph replay output]"
                        )
                    else:
                        lines.append(
                            f"{indent_str}  [statistics skipped: CUDA graph capture in progress]"
                        )
                elif value.numel() > 0:
                    # Convert to float for statistics if possible
                    if value.dtype in [
                        torch.float16,
                        torch.float32,
                        torch.float64,
                        torch.bfloat16,
                        torch.float8_e4m3fn,
                        torch.float8_e5m2,
                    ]:
                        val_float = value.float()
                        lines.append(f"{indent_str}  min={val_float.min().item():.6f}")
                        lines.append(f"{indent_str}  max={val_float.max().item():.6f}")
                        lines.append(
                            f"{indent_str}  mean={val_float.mean().item():.6f}"
                        )
                        nan_count = torch.isnan(val_float).sum().item()
                        lines.append(f"{indent_str}  nan_count={nan_count}")
                        inf_count = torch.isinf(val_float).sum().item()
                        lines.append(f"{indent_str}  inf_count={inf_count}")
                    elif value.dtype in [
                        torch.int8,
                        torch.int16,
                        torch.int32,
                        torch.int64,
                        torch.uint8,
                    ]:
                        lines.append(f"{indent_str}  min={value.min().item()}")
                        lines.append(f"{indent_str}  max={value.max().item()}")
                        lines.append(
                            f"{indent_str}  mean={value.float().mean().item():.6f}"
                        )
            except Exception as e:
                lines.append(f"{indent_str}  [statistics error: {e}]")

        lines.append(f"{indent_str})")
        return "\n".join(lines)

    # Handle FP4Tensor (custom FlashInfer type)
    if hasattr(value, "__class__") and value.__class__.__name__ == "FP4Tensor":
        if level == 1:
            return f"{indent_str}FP4Tensor(...)"

        lines = [f"{indent_str}FP4Tensor("]
        lines.append(
            f"{indent_str}  data={_format_value(value.data, level, indent + 1)}"
        )
        lines.append(
            f"{indent_str}  scale={_format_value(value.scale, level, indent + 1)}"
        )
        lines.append(f"{indent_str}  scale_start_index={value.scale_start_index}")
        if hasattr(value, "original_shape") and value.original_shape is not None:
            lines.append(f"{indent_str}  original_shape={value.original_shape}")
        lines.append(f"{indent_str})")
        return "\n".join(lines)

    # Handle lists
    if isinstance(value, list):
        if len(value) == 0:
            return f"{indent_str}[]"
        if level == 1:
            return f"{indent_str}[list with {len(value)} items]"

        lines = [f"{indent_str}["]
        for i, item in enumerate(value):
            lines.append(
                f"{indent_str}  [{i}]: {_format_value(item, level, indent + 1)}"
            )
        lines.append(f"{indent_str}]")
        return "\n".join(lines)

    # Handle tuples
    if isinstance(value, tuple):
        if len(value) == 0:
            return f"{indent_str}()"
        if level == 1:
            return f"{indent_str}(tuple with {len(value)} items)"

        lines = [f"{indent_str}("]
        for i, item in enumerate(value):
            lines.append(
                f"{indent_str}  [{i}]: {_format_value(item, level, indent + 1)}"
            )
        lines.append(f"{indent_str})")
        return "\n".join(lines)

    # Handle dictionaries
    if isinstance(value, dict):
        if len(value) == 0:
            return f"{indent_str}{{}}"
        if level == 1:
            return f"{indent_str}{{dict with {len(value)} keys}}"

        lines = [f"{indent_str}{{"]
        for key, val in value.items():
            lines.append(
                f"{indent_str}  {repr(key)}: {_format_value(val, level, indent + 1)}"
            )
        lines.append(f"{indent_str}}}")
        return "\n".join(lines)

    # Handle numeric types (int, float, bool)
    if isinstance(value, (int, float, bool, complex)):
        return f"{indent_str}{value}"

    # Handle strings
    if isinstance(value, str):
        return f"{indent_str}{repr(value)}"

    # Default: use repr
    try:
        return f"{indent_str}{repr(value)}"
    except Exception:
        return f"{indent_str}<{type(value).__name__} object>"


def _get_default_params(func: Callable, args: tuple, kwargs: dict) -> dict:
    """
    Extract parameters that have default values but were not explicitly provided.

    Parameters
    ----------
    func : Callable
        The function being called
    args : tuple
        Positional arguments that were provided
    kwargs : dict
        Keyword arguments that were provided
    Returns
    -------
    dict
        Dictionary of parameter names to default values for parameters that were not provided
    """
    try:
        sig = inspect.signature(func)
        default_params = {}
        # Determine which parameters were NOT provided
        for i, (param_name, param) in enumerate(sig.parameters.items()):
            # Skip if parameter has no default
            if param.default is inspect.Parameter.empty:
                continue

            # Check if this parameter was provided
            provided = False

            # Check positional args and keyword args
            if i < len(args) or param_name in kwargs:
                provided = True

            # If not provided, record the default value
            if not provided:
                default_params[param_name] = param.default

        return default_params
    except Exception:
        # If we can't inspect the signature, return empty dict
        return {}


def _log_function_inputs(
    func: Callable, func_name: str, args: tuple, kwargs: dict, level: int
) -> None:
    """
    Log function inputs BEFORE execution for crash safety.

    This ensures inputs are captured even if the function crashes with a CUDA error.

    Parameters
    ----------
    func : Callable
        The function being called (needed to extract default parameters)
    func_name : str
        Name of the function being called
    args : tuple
        Positional arguments
    kwargs : dict
        Keyword arguments
    level : int
        Logging level (3 or 5)
    """
    lines = []
    lines.append("=" * 80)
    lines.append(f"{_get_timestamp()} FlashInfer API Call: {func_name}")
    lines.append("-" * 80)

    # Log explicitly provided inputs
    if args or kwargs:
        # Positional arguments
        if args:
            lines.append("Positional input arguments:")
            for i, arg in enumerate(args):
                lines.append(f"  arg[{i}]:")
                lines.append(_format_value(arg, level, indent=2))
        # Keyword arguments
        if kwargs:
            lines.append("Keyword input arguments:")
            for key, value in kwargs.items():
                lines.append(f"  {key}=")
                lines.append(_format_value(value, level, indent=2))
    else:
        lines.append("(No explicit arguments)")
    # Log default parameters that were not explicitly provided
    default_params = _get_default_params(func, args, kwargs)
    if default_params:
        lines.append("Default parameters (not explicitly provided):")
        for param_name, default_value in default_params.items():
            lines.append(f"  {param_name}= [DEFAULT]")
            lines.append(_format_value(default_value, level, indent=2))
    _logger.debug("\n".join(lines))


def _log_function_outputs(func_name: str, result: Any, level: int) -> None:
    """
    Log function outputs AFTER successful execution.
    Parameters
    ----------
    func_name : str
        Name of the function
    result : Any
        Function return value
    level : int
        Logging level (3 or 5)
    """
    lines = []
    # Log outputs
    lines.append("Output value:")
    lines.append(_format_value(result, level, indent=1))

    lines.append("=" * 80)
    lines.append("")  # Empty line for readability

    _logger.debug("\n".join(lines))


# ---------------------------------------------------------------------------
# Trace template registry
# ---------------------------------------------------------------------------
# Populated automatically by _attach_fi_trace whenever @flashinfer_api is
# given a trace= argument.  Each entry is (original_func, template, label)
# where label is the template's name_prefix (or op_type as fallback).
#
# For dispatch callables (trace=some_fn), every template listed in
# some_fn.templates is registered if that attribute exists.
#
# Read by tests/trace/test_fi_trace_template_consistency.py to auto-discover
# all registered templates without requiring manual maintenance.
_TRACE_REGISTRY: List[Tuple[Callable, Any, str]] = []
# Runtime selectors are stored separately so the stable registry tuple remains
# concrete-template-only and decorated callables need no private attributes.
_TRACE_DISPATCHERS: Dict[Callable, Callable] = {}

_TRACE_FI_API_ALIASES = {
    "flashinfer.mla._batch_mla._wrapper.BatchMLAPagedAttentionWrapper.run": (
        "flashinfer.mla._core.BatchMLAPagedAttentionWrapper.run"
    ),
}


# PrimTS attention features live under ``prims_ts/variants/`` but keep their
# public module paths, so their trace tags keep the paths without ``variants``.
_TRACE_FI_API_PREFIX_ALIASES = (
    ("flashinfer.attention.prims_ts.variants.", "flashinfer.attention.prims_ts."),
)


def _trace_fi_api_for(original: Callable) -> str:
    module = getattr(original, "__module__", "") or ""
    qualname = getattr(original, "__qualname__", "") or ""
    fi_api = f"{module}.{qualname}" if module else qualname
    for prefix, public_prefix in _TRACE_FI_API_PREFIX_ALIASES:
        if fi_api.startswith(prefix):
            fi_api = public_prefix + fi_api[len(prefix) :]
    return _TRACE_FI_API_ALIASES.get(fi_api, fi_api)


def _attach_fi_trace(
    wrapped: Callable,
    original: Callable,
    trace_template=None,
) -> Callable:
    """Attach a ``fi_trace`` callable to *wrapped*.

    Three resolution strategies, tried in order:

    1. **Dispatch callable** (new interface): if *trace_template* is a
       plain callable (not a ``TraceTemplate``), it is called at trace time
       with the bound kwargs and must return the appropriate
       :class:`~flashinfer.trace.TraceTemplate` for that invocation.  Use
       this when a single API function needs different templates depending on
       a runtime parameter (e.g. ``routing_method_type``).
    2. **Explicit template** (new interface): if *trace_template* is a
       :class:`~flashinfer.trace.TraceTemplate`, use it directly.
    3. **Registry lookup** (legacy interface): look up the qualname of
       *original* in the old ``_REGISTRY`` dict in ``flashinfer.fi_trace``.

    When ``FLASHINFER_TRACE_DUMP=1`` is set and a template is provided, the
    returned callable also auto-dumps a trace JSON on every invocation
    (deduplication: same-named files are written only once per process).

    The attachment is a no-op when neither strategy finds a spec.
    """
    try:
        if trace_template is not None:
            from flashinfer.trace.template import (  # noqa: PLC0415
                TraceTemplate,
                _is_trace_dump_enabled,
            )

            fi_api = _trace_fi_api_for(original)

            fi_init_fn: Optional[Callable] = None
            if isinstance(trace_template, TraceTemplate):
                # Static template: pre-build the fi_trace callable once.
                fi_trace_fn = trace_template.build_fi_trace_fn(fi_api)
                # Register for auto-discovery by consistency tests.
                label = trace_template.name_prefix or trace_template.op_type
                _TRACE_REGISTRY.append((original, trace_template, label))
                # Static template: expose .init directly if set.
                if getattr(trace_template, "init", None) is not None:
                    fi_init_fn = trace_template.init
            else:
                # Dispatch callable: *trace_template* is a function
                # ``(save_dir=None, name=None, **kwargs) -> TraceTemplate``.
                # Resolve the template at call time and cache per template
                # instance to avoid rebuilding extractors on every call.
                # If the dispatch function exposes a .templates iterable,
                # register each template for auto-discovery.
                dispatch_templates = tuple(
                    tpl
                    for tpl in getattr(trace_template, "templates", ())
                    if isinstance(tpl, TraceTemplate)
                )
                for tpl in dispatch_templates:
                    _label = tpl.name_prefix or tpl.op_type
                    _TRACE_REGISTRY.append((original, tpl, _label))
                _dispatch_fn = trace_template
                _TRACE_DISPATCHERS[original] = _dispatch_fn
                _fi_trace_cache: Dict[int, Callable] = {}

                def fi_trace_fn(
                    save_dir=None,
                    name=None,
                    **kwargs: Any,
                ) -> Dict[str, Any]:
                    tpl = _dispatch_fn(save_dir=None, name=None, **kwargs)
                    if tpl is None:
                        return {}
                    tpl_id = id(tpl)
                    if tpl_id not in _fi_trace_cache:
                        _fi_trace_cache[tpl_id] = tpl.build_fi_trace_fn(fi_api)
                    return _fi_trace_cache[tpl_id](
                        save_dir=save_dir, name=name, **kwargs
                    )

                # Dispatch case: fi_init must also dispatch by kwargs. We
                # attach a callable that resolves the template via the
                # dispatch fn and forwards the call to its .init. This
                # branch is only used by MoE routing variants today.
                def _dispatch_fi_init(**kwargs: Any) -> Any:
                    tpl = _dispatch_fn(save_dir=None, name=None, **kwargs)
                    if tpl is None or getattr(tpl, "init", None) is None:
                        raise RuntimeError(
                            f"No init function available for the resolved "
                            f"template (fi_api={fi_api})"
                        )
                    return tpl.init(**kwargs)

                # Expose fi_init if known dispatch targets have init support.
                # If a dispatch callable does not publish .templates, still
                # attach the resolver and let it validate the chosen template
                # at call time.
                if not dispatch_templates or any(
                    getattr(tpl, "init", None) is not None for tpl in dispatch_templates
                ):
                    fi_init_fn = _dispatch_fi_init

            wrapped.fi_trace = fi_trace_fn  # type: ignore[attr-defined]
            if fi_init_fn is not None:
                wrapped.fi_init = fi_init_fn  # type: ignore[attr-defined]

            # Auto-dump wrapper: checked lazily at call time so that callers
            # can set FLASHINFER_TRACE_DUMP after importing flashinfer (e.g.
            # when running via ``python -m``).
            _inner = wrapped
            _sig = inspect.signature(original)

            # Track which (function, error-type) pairs have already been warned
            # about so we emit at most one diagnostic per failure class per process.
            _autodump_warned: set = set()

            @functools.wraps(_inner)
            def _auto_dump_wrapper(*args, **kwargs):
                # Generate trace BEFORE the actual call (crash-safe: schema
                # depends only on input shapes/dtypes, not on whether the
                # computation succeeds).
                if _is_trace_dump_enabled():
                    try:
                        bound = _sig.bind(*args, **kwargs)
                        bound.apply_defaults()
                        fi_trace_fn(**dict(bound.arguments))
                    except Exception as _exc:
                        # Non-fatal: the API call still runs. Warn once per
                        # (function, error-type) so users get a diagnostic
                        # instead of silently missing a trace JSON.
                        _key = (fi_api, type(_exc).__name__)
                        if _key not in _autodump_warned:
                            _autodump_warned.add(_key)
                            import warnings as _warnings  # noqa: PLC0415

                            _warnings.warn(
                                f"[flashinfer] fi_trace auto-dump failed for "
                                f"'{fi_api}': {type(_exc).__name__}: {_exc}. "
                                f"Further occurrences of this error for this API "
                                f"will be suppressed.",
                                stacklevel=2,
                            )
                return _inner(*args, **kwargs)

            _auto_dump_wrapper.fi_trace = fi_trace_fn  # type: ignore[attr-defined]
            if fi_init_fn is not None:
                _auto_dump_wrapper.fi_init = fi_init_fn  # type: ignore[attr-defined]
            return _auto_dump_wrapper
        else:
            # Legacy registry lookup (kept for backwards compatibility).
            from flashinfer.fi_trace import _REGISTRY, build_fi_trace_fn  # noqa: PLC0415

            qualname = getattr(original, "__qualname__", "")
            spec = _REGISTRY.get(qualname)
            if spec is not None:
                wrapped.fi_trace = build_fi_trace_fn(spec)  # type: ignore[attr-defined]
    except Exception as _exc:
        # Warn instead of silently swallowing: a broken trace template should
        # be visible to the developer during import, not discovered later as a
        # confusing AttributeError when calling func.fi_trace(...).
        _func_name = getattr(original, "__qualname__", repr(original))
        import warnings  # noqa: PLC0415

        warnings.warn(
            f"[flashinfer] Failed to attach fi_trace to '{_func_name}': "
            f"{type(_exc).__name__}: {_exc}\n"
            f"The function will work normally but fi_trace will be unavailable. "
            f"Fix the TraceTemplate passed to @flashinfer_api(trace=...).",
            stacklevel=3,
        )
    return wrapped


def flashinfer_api(
    func: Callable = None,
    *,
    trace=None,
    pdl_static: Tuple[str, ...] = (),
    mutates_args=None,
) -> Callable:
    """
    Decorator to FlashInfer's APIs.

    ``pdl_static`` names the tensor parameters that the preceding kernel never
    writes, such as weights, so that a PDL launch may read them before
    ``griddepcontrol.wait``. Every other tensor parameter is read after it.

    .. warning::
        This API logging feature is experimental and may change in future versions.

    Currently logs input and output values of the function using Python's logging library.
    This decorator integrates with Python's standard logging infrastructure while
    maintaining zero overhead when disabled (FLASHINFER_LOGLEVEL=0).

    ``mutates_args`` declares named inputs modified by public wrappers that
    delegate to internal custom ops. Snapshot logging uses the declaration at
    this boundary; it is attached once at decoration time.

    Environment Variables
    ---------------------
    FLASHINFER_LOGLEVEL : int (default: 0)
        - 0: No logging (zero overhead - decorator returns original function)
        - 1: Log function name only (logged BEFORE execution - crash-safe)
        - 3: Log function name + inputs/outputs with metadata (inputs logged BEFORE execution - crash-safe)
        - 5: Log function name + inputs/outputs with metadata + tensor statistics (inputs logged BEFORE execution - crash-safe)
        - 10: Level 5 logging + dump metadata and input/output tensors to disk for reproducibility (preserves stride/contiguity)

    FLASHINFER_LOGDEST : str (default: "stdout")
        - "stdout": Log to standard output
        - "stderr": Log to standard error
        - <path>: Log to specified file path
        - Use %i in path for process ID substitution (e.g., "log_%i.txt" -> "log_12345.txt")

    Level 10 Tensor Dumping (additional variables):
    FLASHINFER_DUMP_DIR : str (default: "flashinfer_dumps")
        - Directory where tensor dumps are saved

    FLASHINFER_DUMP_MAX_SIZE_GB : float (default: 20)
        - Maximum total size of dumps in GB

    FLASHINFER_DUMP_MAX_COUNT : int (default: 1000)
        - Maximum number of function call dumps

    FLASHINFER_DUMP_SAFETENSORS : int (default: 0)
        - 0: Use torch.save format (preserves stride/contiguity)
        - 1: Use safetensors format (no pickle, but loses stride info)

    FLASHINFER_DUMP_INCLUDE : str (default: "")
        - Comma-separated list of patterns to include for dumping (fnmatch-style)

    FLASHINFER_DUMP_EXCLUDE : str (default: "")
        - Comma-separated list of patterns to exclude for dumping (fnmatch-style)

    Examples
    --------
    Basic usage:

    >>> @flashinfer_api
    ... def my_function(x, y):
    ...     return x + y

    Notes
    -----
    - Key header lines include a timestamp in the format: [YYYY-MM-DD HH:MM:SS]
      (e.g., "FlashInfer API Call: function_name", "FlashInfer API Logging - System Information")
    - When FLASHINFER_LOGLEVEL=0, the decorator has truly zero overhead
      as it returns the original function unchanged.
    - Function names and inputs are logged BEFORE execution:
      - Level 1: Function name only
      - Levels 3-5: Function name + inputs with metadata
      This means critical debugging information is preserved even if the function
      crashes (e.g., CUDA illegal memory access, out-of-bounds, etc.).
    - Outputs are logged AFTER successful execution for levels 3 and 5.
    - **CUDA Graph Compatibility**: At level 5, tensor statistics (min/max/mean/nan/inf)
      are computed by a small captured CUDA kernel that emits one line per tensor
      via device-side printf on graph replay. The host log records a correlation id
      ("[stats deferred to GPU kernel: id=N ...]") so the kernel output
      ("[flashinfer stats] id=N ...") can be matched back to the API call/argument.
      Supported dtypes: float32, float16, bfloat16, int32, int64, uint8. For other
      dtypes the legacy "[statistics skipped: CUDA graph capture in progress]" message
      is emitted.
    - **CUDA Graph Compatibility (Level 10)**: tensor dumps captured inside CUDA
      graphs store tensor references and defer the actual ``inputs.pt``/
      ``outputs.pt`` writes. FlashInfer installs a ``CUDAGraph.replay`` hook at
      level 10, so normal PyTorch graph replays are flushed automatically into
      immutable ``graph_flushes/flush_XXXX`` snapshots; the root
      ``inputs.pt``/``outputs.pt`` files still contain the latest flush for
      compatibility. This is expensive. Use :func:`clear_graph_dumps` once
      you're done with the captured graph to drop the deferred-write registry.
    - The %i pattern is automatically replaced with the process ID for multi-process environments.
    - The logger does not propagate to the root logger to avoid duplicate logs.
    """

    # If logging is disabled, return original function with zero overhead.
    # We still attach fi_trace so it is always available regardless of log level.
    def attach(wrapped: Callable, original: Callable) -> Callable:
        wrapped.pdl_static = frozenset(pdl_static)  # type: ignore[attr-defined]
        if mutates_args is not None:
            names = (
                (mutates_args,)
                if isinstance(mutates_args, str)
                else tuple(mutates_args)
            )
            # Dumps inspect the original callable, and callers see the wrapper.
            original.__dict__["_flashinfer_mutates_args"] = names
            wrapped.__dict__["_flashinfer_mutates_args"] = names
        return _attach_fi_trace(wrapped, original, trace_template=trace)

    if _API_LOG_LEVEL == 0:
        if func is None:
            return lambda f: attach(f, f)
        return attach(func, func)

    def decorator(f: Callable) -> Callable:
        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            # Determine function name (with class name if applicable)
            func_name = f.__name__
            self_id = None
            if args and hasattr(args[0], "__class__"):
                try:
                    class_name = args[0].__class__.__name__
                    # Stateful entry points whose class name does not contain
                    # "Wrapper" must be listed explicitly, or the log line
                    # degrades to a bare method name. "MoELayer" needs this more
                    # than most: its entry point is ``__call__``, so without the
                    # prefix every unified-MoE call logs as "__call__" -- both
                    # unreadable and useless as a FLASHINFER_DUMP_INCLUDE /
                    # FLASHINFER_DUMP_EXCLUDE pattern, since it would also match
                    # any other decorated ``__call__``.
                    if "Wrapper" in class_name or class_name in [
                        "BatchMLAPagedAttentionWrapper",
                        "MoELayer",
                        "NVFP4KVMaterializer",
                        "MNNVLCuteDSLAllGatherDualNormWorkspace",
                        "MNNVLCuteDSLAllGatherNormQuantWorkspace",
                        "MNNVLCuteDSLMoEFinalizeAllReduceWorkspace",
                    ]:
                        func_name = f"{class_name}.{func_name}"
                        self_id = id(args[0])
                except Exception:
                    pass

            # Level 10: Dump inputs BEFORE execution (crash-safe)
            dump_dir = None
            if _API_LOG_LEVEL >= 10:
                try:
                    dump_dir = _dump_function_inputs(
                        f, func_name, args, kwargs, self_id=self_id
                    )
                    if dump_dir:
                        _logger.debug(f"Inputs dumped to: {dump_dir}")
                except Exception as e:
                    _logger.error(f"[DUMP ERROR (inputs) in {func_name}]: {e}")

            # Log BEFORE execution (crash-safe for all levels!)
            #
            # NOTE: at level 3+ we also gate by FLASHINFER_DUMP_INCLUDE /
            # FLASHINFER_DUMP_EXCLUDE so the heavy stat collection
            # (level-5 stats: min/max/mean/nan/inf, plus the device-side
            # printf path under graph capture) is skipped for APIs the
            # caller didn't select. Without this gate, setting
            # FLASHINFER_LOGLEVEL=10 inside a real workload (e.g. sglang
            # warmup) emits tens of millions of stat lines from APIs the
            # user never asked to dump, which can overrun upstream HTTP
            # health checks and abort startup. Level 1 is unconditional —
            # it's just a single name line per call and useful as a
            # lightweight call trace.
            try:
                if _API_LOG_LEVEL == 1:
                    # Level 1: Just log function name before execution (crash-safe)
                    _logger.debug(
                        f"{_get_timestamp()} FlashInfer API Call: {func_name}"
                    )
                elif _API_LOG_LEVEL >= 3 and _should_dump_function(func_name):
                    # Level 3+: Log full inputs before execution (crash-safe)
                    # For level 10, we use level 5 logging (includes statistics)
                    effective_level = min(_API_LOG_LEVEL, 5)  # Cap at 5 for logging
                    _log_function_inputs(f, func_name, args, kwargs, effective_level)
            except Exception as e:
                _logger.error(f"[LOGGING ERROR in {func_name} (pre-execution)]: {e}")

            # Call the original function (may crash here with CUDA errors)
            result = f(*args, **kwargs)

            # Log outputs AFTER successful execution (level 3+ only)
            try:
                if _API_LOG_LEVEL >= 3 and _should_dump_function(func_name):
                    # Level 3+: Log outputs (inputs were already logged above)
                    effective_level = min(_API_LOG_LEVEL, 5)
                    _log_function_outputs(func_name, result, effective_level)
            except Exception as e:
                _logger.error(f"[LOGGING ERROR in {func_name} (outputs)]: {e}")

            # Level 10: Dump outputs AFTER successful execution (crash-safe)
            if _API_LOG_LEVEL >= 10 and dump_dir:
                try:
                    _dump_function_outputs(dump_dir, result, args=args, kwargs=kwargs)
                    _logger.info(f"Outputs dumped to: {dump_dir}")
                except Exception as e:
                    _logger.error(f"[DUMP ERROR (outputs) in {func_name}]: {e}")

            return result

        return attach(wrapper, f)

    if func is None:
        return decorator
    return decorator(func)


# ---------------------------------------------------------------------------
# Experimental API and backend gating
#
# See flashinfer/experimental/README.md for the full policy governing
# experimental APIs and backends.
#
# Opting in is explicit and needs no environment variable: calling a function
# marked @flashinfer_experimental_api, or naming an experimental backend
# (backend="<name>") in a stable API. The environment variable below gates
# only *automatic* selection -- backend="auto" (heuristics and autotuning) may
# pick an experimental backend only when it is set.
# ---------------------------------------------------------------------------

_EXPERIMENTAL_AUTO_ENV_VAR = "FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS"

# (api_name, backend) pairs that have already emitted an ExperimentalWarning.
_WARNED_EXPERIMENTAL_BACKENDS: set = set()


class ExperimentalWarning(UserWarning):
    """Warning emitted on first use of experimental FlashInfer functionality.

    Emitted once per experimental API (``@flashinfer_experimental_api``) and
    once per (stable API, experimental backend) pair. Experimental APIs and
    backends provide no compatibility or long-term support guarantees and may
    change or be removed without deprecation.
    """


def experimental_auto_backends_allowed() -> bool:
    """Return whether ``backend="auto"`` may select experimental backends.

    True when ``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1``. This is the
    only thing the variable controls: explicitly calling an experimental API,
    or explicitly naming an experimental backend, never requires it.

    The environment variable is read on every call so the gate can be
    toggled at runtime (e.g. in tests). The check is a single dict lookup
    and is not a hot-path concern.
    """
    return os.environ.get(_EXPERIMENTAL_AUTO_ENV_VAR, "0") == "1"


_CAKE_AUTO_CANDIDATES_ENV_VAR = "FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES"


def cake_auto_candidates_enabled() -> bool:
    """Return whether automatic selection may add Cake backends as candidates.

    Several APIs append their Cake backend as the last candidate of a measured
    selection (``flashinfer.autotune()`` or ``MoELayer``'s per-bucket timing).
    The appended candidate never changes the untuned default, which stays the
    first candidate, and wins only when it measures faster. One exception:
    untuned ``backend="auto"`` of ``mm_mxfp8``, ``mm_fp8`` and ``mm_bf16`` runs
    the Cake program directly on the few measured ``sm_107a`` decode shapes
    their docstrings list.
    ``FLASHINFER_DISABLE_CAKE_AUTO_CANDIDATES=1`` removes those candidates and
    those direct routes.
    Explicit ``backend="cake"`` is not affected. Experimental Cake backends
    additionally need ``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1``.

    The environment variable is read on every call.
    """
    return os.environ.get(_CAKE_AUTO_CANDIDATES_ENV_VAR, "0") != "1"


def _experimental_auto_backends_message(feature: str) -> str:
    return (
        f"automatic backend selection for '{feature}' considers only stable "
        f'backends. Set {_EXPERIMENTAL_AUTO_ENV_VAR}=1 to let backend="auto" '
        f"(dispatch and autotuning) include experimental backends, or select the "
        f"experimental backend explicitly with backend=. Experimental backends "
        f"provide no compatibility guarantees and may change or be removed "
        f"without deprecation."
    )


def require_experimental_auto_backends(feature: str) -> None:
    """Raise ``RuntimeError`` unless automatic selection may use experimental backends.

    For stable APIs that route ``backend="auto"`` by hand (without
    ``@backend_requirement``, which applies this gate itself): call this in the
    automatic-routing branch before handing off to an experimental backend.
    Do **not** call it on the explicit ``backend="<experimental>"`` branch --
    explicit selection is already the user's opt-in.

    >>> if backend == "auto" and candidate == "experimental_xyz":
    ...     require_experimental_auto_backends("mm_xyz -> experimental_xyz")
    ...     from flashinfer.experimental import xyz  # deferred import
    ...     return xyz.run(...)

    Parameters
    ----------
    feature : str
        Human-readable description used in the error message.
    """
    if not experimental_auto_backends_allowed():
        raise RuntimeError(_experimental_auto_backends_message(feature))


def warn_experimental_backend_once(
    api_name: str, backend: str, *, automatic: bool = False
) -> None:
    """Emit :class:`ExperimentalWarning` once per ``(api_name, backend)`` pair.

    Used by ``@backend_requirement`` when a stable API selects a backend marked
    with ``@experimental_backend``, whether explicitly (``automatic=False``) or
    through ``backend="auto"`` with the opt-in set (``automatic=True``).
    """
    key = (api_name, backend)
    if key in _WARNED_EXPERIMENTAL_BACKENDS:
        return
    _WARNED_EXPERIMENTAL_BACKENDS.add(key)
    how = "may be selected automatically for" if automatic else "selected for"
    warnings.warn(
        f"experimental backend '{backend}' {how} '{api_name}': it provides no "
        f"compatibility guarantees and may change or be removed without "
        f"deprecation.",
        ExperimentalWarning,
        stacklevel=3,
    )


def flashinfer_experimental_api(
    func: Callable = None,
    *,
    trace=None,
    feature: Optional[str] = None,
) -> Callable:
    """Decorator marking a public FlashInfer API as experimental.

    Composes with :func:`flashinfer_api` (the wrapped function keeps API
    logging, tensor dumping, and ``fi_trace`` support) and additionally:

    - emits an :class:`ExperimentalWarning` once per decorated function, on
      first use;
    - sets ``is_experimental = True`` on the returned function so tooling can
      mechanically identify experimental APIs;
    - prepends an experimental-status warning to the docstring (picked up by
      Sphinx).

    Calling an experimental API is itself the opt-in; no environment variable
    is required. ``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS`` only affects
    ``backend="auto"`` selection inside stable APIs (see
    ``flashinfer.utils.experimental_backend``).

    Experimental APIs live in core (not under ``flashinfer.experimental``)
    but must keep backend-specific logic under ``flashinfer.experimental``;
    see ``flashinfer/experimental/README.md`` for the placement rules.

    Parameters
    ----------
    trace : Optional[TraceTemplate]
        Forwarded to :func:`flashinfer_api`. Optional for experimental APIs.
    feature : Optional[str]
        Human-readable feature name used in the warning and docstring banner.
        Defaults to the function's qualified name.

    Examples
    --------
    >>> @flashinfer_experimental_api
    ... def my_new_op(x, y):
    ...     ...
    """

    def decorator(f: Callable) -> Callable:
        # Mark the original too: flashinfer_api registers `f` (not the wrapper)
        # in _TRACE_REGISTRY, and the stable trace tests filter on this flag.
        f.is_experimental = True  # type: ignore[attr-defined]
        logged = flashinfer_api(f, trace=trace)
        feature_name = feature if feature is not None else f.__qualname__
        warned = False

        @functools.wraps(logged)
        def wrapper(*args, **kwargs):
            nonlocal warned
            if not warned:
                warned = True
                warn_msg = (
                    f"'{feature_name}' is an experimental FlashInfer API: it "
                    f"provides no compatibility guarantees and may change or be "
                    f"removed without deprecation."
                )
                warnings.warn(warn_msg, ExperimentalWarning, stacklevel=2)
            return logged(*args, **kwargs)

        wrapper.is_experimental = True  # type: ignore[attr-defined]
        wrapper.experimental_feature = feature_name  # type: ignore[attr-defined]
        banner = (
            ".. warning::\n"
            f"    ``{feature_name}`` is experimental: it provides no "
            f"compatibility guarantees and may change or be removed without "
            f"deprecation."
        )
        wrapper.__doc__ = (
            banner if logged.__doc__ is None else banner + "\n\n" + logged.__doc__
        )
        return wrapper

    if func is None:
        return decorator
    return decorator(func)
