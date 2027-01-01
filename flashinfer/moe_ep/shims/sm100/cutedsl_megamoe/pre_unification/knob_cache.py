# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MegaMoE file compatibility for retained Blackwell tuning results.

Managed v2 records and this file use the same result payload. Automatic layers
check managed results first; explicit ``knobs="cache"`` retains file lookup and
heuristic fallback. ``knobs=None`` on the layer uses defaults without lookup.

``FLASHINFER_MOE_EP_KNOB_CACHE`` selects the file, or disables it with ``off``.
The default is ``~/.cache/flashinfer/moe_ep_knob_cache.json``. Replay prefers a
matching live-token bucket at the requested capacity, then full-capacity records
from the nearest compatible capacity. Geometry, wire format, numerical policy
and in-kernel reduction permission still constrain matching.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import os
import tempfile
import warnings
from typing import Any, Dict, List, Optional, Tuple

from flashinfer.moe_ep._compat import deprecated_aliases
from flashinfer.moe_ep.shims._cache_compat import is_native_record

_KEY_FIELDS = (
    "device",
    "dtype",
    "world_size",
    "hidden",
    "intermediate",
    "num_experts",
    "topk",
    "combine_dtype",
)


def _cache_path() -> Optional[str]:
    raw = os.environ.get("FLASHINFER_MOE_EP_KNOB_CACHE", "")
    if raw.strip().lower() in ("0", "off", "none", "disable", "disabled"):
        return None
    if raw:
        return os.path.expanduser(raw)
    return os.path.expanduser("~/.cache/flashinfer/moe_ep_knob_cache.json")


def knob_cache_path() -> Optional[str]:
    """Resolved knob-cache file path, or None when the cache is disabled.

    Public wrapper so callers outside the shim never import ``_cache_path``
    (tests monkeypatch that name; routing through this wrapper at call time
    keeps their patches effective).
    """
    return _cache_path()


def _current_device_name() -> str:
    import torch

    if torch.cuda.is_available():
        return torch.cuda.get_device_name(torch.cuda.current_device())
    return "cpu"


def _load_entries(path: str) -> List[Dict[str, Any]]:
    from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION

    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        return []
    except (json.JSONDecodeError, OSError) as exc:
        warnings.warn(
            f"[moe_ep-knob-cache] unreadable cache {path!r} ({exc}); "
            "ignoring it (lookups fall back to the built-in heuristic).",
            RuntimeWarning,
            stacklevel=3,
        )
        return []
    if not isinstance(data, dict) or data.get("version") != KNOB_CACHE_VERSION:
        warnings.warn(
            f"[moe_ep-knob-cache] {path!r} has unsupported version "
            f"{data.get('version') if isinstance(data, dict) else '?'}; ignoring.",
            RuntimeWarning,
            stacklevel=3,
        )
        return []
    entries = data.get("entries", [])
    if not isinstance(entries, list):
        return []
    # Drop non-dict elements too: lookup_knobs/record_knobs call e.get() on
    # every entry, and a corrupted-but-valid-JSON cache must degrade, not raise.
    return [e for e in entries if isinstance(e, dict)]


def _knobs_to_json(knobs: Dict[str, Any]) -> Dict[str, Any]:
    # Tuples (mma tile / cluster / epi_flag_batch) become JSON lists.
    return {k: list(v) if isinstance(v, tuple) else v for k, v in knobs.items()}


def _knobs_from_json(knobs: Dict[str, Any]) -> Dict[str, Any]:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in knobs.items()}


def _entry_needs_ikr(entry: Dict[str, Any]) -> bool:
    """Whether a recorded winner requires ikr"""
    knobs = entry.get("knobs")
    return bool(isinstance(knobs, dict) and knobs.get("in_kernel_fc2_reduce"))


@deprecated_aliases(
    apply_topk_in_fc1="apply_routing_weights_before_fc2",
    defer_topk_reduce="use_custom_finalize",
)
def _matching_entries(
    *,
    dtype: str,
    world_size: int,
    hidden: int,
    intermediate: int,
    num_experts: int,
    topk: int,
    max_tokens: int,
    combine_dtype: str = "bf16",
    enable_in_kernel_fc2_reduce: bool = False,
    apply_routing_weights_before_fc2: bool = False,
    use_custom_finalize: bool = False,
    device: Optional[str] = None,
    entries: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Return the cached knob dict for this session key, or ``None`` on miss.

    ``enable_in_kernel_fc2_reduce`` indicates whether the user has opted in to in_kernel_fc2_reduce.
    """
    if entries is None:
        path = _cache_path()
        if path is None:
            return []
        entries = _load_entries(path)
    key = dict(
        device=device if device is not None else _current_device_name(),
        dtype=dtype,
        world_size=world_size,
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_experts,
        topk=topk,
        combine_dtype=combine_dtype,
    )
    matches = [
        e
        for e in entries
        if all(e.get(f) == key[f] for f in _KEY_FIELDS)
        and e.get("apply_routing_weights_before_fc2")
        == apply_routing_weights_before_fc2
        and e.get("use_custom_finalize", False) == use_custom_finalize
        and is_native_record(e)
        and e.get("profile") in (None, "live_tokens")
        and isinstance(e.get("knobs"), dict)
        and isinstance(e.get("max_tokens"), int)
        and (enable_in_kernel_fc2_reduce or not _entry_needs_ikr(e))
    ]
    return matches


@deprecated_aliases(
    apply_topk_in_fc1="apply_routing_weights_before_fc2",
    defer_topk_reduce="use_custom_finalize",
)
def live_token_buckets(**kwargs: Any) -> List[int]:
    from flashinfer.moe_ep.core.tuning import live_buckets

    return live_buckets(_matching_entries(**kwargs), kwargs["max_tokens"])


@deprecated_aliases(
    apply_topk_in_fc1="apply_routing_weights_before_fc2",
    defer_topk_reduce="use_custom_finalize",
)
def lookup_knobs(
    *,
    dtype: str,
    world_size: int,
    hidden: int,
    intermediate: int,
    num_experts: int,
    topk: int,
    max_tokens: int,
    live_tokens: Optional[int] = None,
    combine_dtype: str = "bf16",
    enable_in_kernel_fc2_reduce: bool = False,
    apply_routing_weights_before_fc2: bool = False,
    use_custom_finalize: bool = False,
    device: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    entry = lookup_record(
        dtype=dtype,
        world_size=world_size,
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_experts,
        topk=topk,
        max_tokens=max_tokens,
        live_tokens=live_tokens,
        combine_dtype=combine_dtype,
        enable_in_kernel_fc2_reduce=enable_in_kernel_fc2_reduce,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        use_custom_finalize=use_custom_finalize,
        device=device,
    )
    return None if entry is None else _knobs_from_json(entry["knobs"])


def lookup_record(
    *,
    dtype: str,
    world_size: int,
    hidden: int,
    intermediate: int,
    num_experts: int,
    topk: int,
    max_tokens: int,
    live_tokens: Optional[int] = None,
    combine_dtype: str = "bf16",
    enable_in_kernel_fc2_reduce: bool = False,
    apply_routing_weights_before_fc2: bool = False,
    use_custom_finalize: bool = False,
    device: Optional[str] = None,
    entries: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    from flashinfer.moe_ep.core.tuning import select_token_entries

    matches = _matching_entries(
        entries=entries,
        dtype=dtype,
        world_size=world_size,
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_experts,
        topk=topk,
        max_tokens=max_tokens,
        combine_dtype=combine_dtype,
        enable_in_kernel_fc2_reduce=enable_in_kernel_fc2_reduce,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        use_custom_finalize=use_custom_finalize,
        device=device,
    )
    matches = select_token_entries(matches, max_tokens, live_tokens)
    if not matches:
        return None
    # Key of `(tokens, ~ikr)` causes the IKR config to be selected by min()
    # An IKR entry may not exist if
    #  1. the offline autotuner ran with IKR disabled
    #  2. the fastest config is IKR disabled
    #  3. `enable_in_kernel_fc2_reduce` is False and was filtered out above
    at_or_above = [e for e in matches if e["max_tokens"] >= max_tokens]
    if at_or_above:
        best = min(
            at_or_above, key=lambda e: (e["max_tokens"], not _entry_needs_ikr(e))
        )
    else:
        best = max(matches, key=lambda e: (e["max_tokens"], _entry_needs_ikr(e)))
    return best


@deprecated_aliases(
    apply_topk_in_fc1="apply_routing_weights_before_fc2",
    defer_topk_reduce="use_custom_finalize",
)
def record_knobs(
    knobs: Dict[str, Any],
    *,
    dtype: str,
    world_size: int,
    hidden: int,
    intermediate: int,
    num_experts: int,
    topk: int,
    max_tokens: int,
    live_tokens: Optional[int] = None,
    combine_dtype: str = "bf16",
    apply_routing_weights_before_fc2: bool = False,
    use_custom_finalize: bool = False,
    device: Optional[str] = None,
    p50_us: Optional[float] = None,
    source: str = "autotune",
) -> Optional[str]:
    """Record one winner atomically; return None when the file is disabled."""
    return write_record(
        make_record(
            knobs,
            dtype=dtype,
            world_size=world_size,
            hidden=hidden,
            intermediate=intermediate,
            num_experts=num_experts,
            topk=topk,
            max_tokens=max_tokens,
            live_tokens=live_tokens,
            combine_dtype=combine_dtype,
            apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
            use_custom_finalize=use_custom_finalize,
            device=device,
            p50_us=p50_us,
            source=source,
        )
    )


def make_record(
    knobs: Dict[str, Any],
    *,
    dtype: str,
    world_size: int,
    hidden: int,
    intermediate: int,
    num_experts: int,
    topk: int,
    max_tokens: int,
    live_tokens: Optional[int] = None,
    combine_dtype: str = "bf16",
    apply_routing_weights_before_fc2: bool = False,
    use_custom_finalize: bool = False,
    device: Optional[str] = None,
    p50_us: Optional[float] = None,
    source: str = "autotune",
) -> Dict[str, Any]:
    """Build a MegaMoE winner record without reading or writing a file."""
    if live_tokens is None:
        live_tokens = max_tokens
    if type(live_tokens) is not int or not 0 <= live_tokens <= max_tokens:
        raise ValueError("live_tokens must be between zero and max_tokens")
    entry = dict(
        device=device if device is not None else _current_device_name(),
        dtype=dtype,
        world_size=world_size,
        hidden=hidden,
        intermediate=intermediate,
        num_experts=num_experts,
        topk=topk,
        combine_dtype=combine_dtype,
        max_tokens=max_tokens,
        live_tokens=live_tokens,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        use_custom_finalize=use_custom_finalize,
        knobs=_knobs_to_json(knobs),
        p50_us=p50_us,
        source=source,
        tuned_at=datetime.datetime.now().isoformat(timespec="seconds"),
    )
    return entry


def _same_record(left, right):
    return (
        all(left.get(field) == right.get(field) for field in _KEY_FIELDS)
        and left.get("max_tokens") == right["max_tokens"]
        and left.get("live_tokens", left.get("max_tokens")) == right["live_tokens"]
        and left.get("apply_routing_weights_before_fc2")
        == right["apply_routing_weights_before_fc2"]
        and left.get("use_custom_finalize", False) == right["use_custom_finalize"]
        and left.get("allow_nondeterministic", False)
        == right.get("allow_nondeterministic", False)
        and left.get("execution_contract") == right.get("execution_contract")
        and is_native_record(left)
        and is_native_record(right)
        and left.get("profile") in (None, "live_tokens")
        and _entry_needs_ikr(left) == _entry_needs_ikr(right)
    )


def write_record(entry: Dict[str, Any], *, overwrite: bool = True) -> Optional[str]:
    """Export a selected record, retaining its measured workload and timestamp."""
    path = _cache_path()
    if path is None:
        return None
    try:
        entries = _load_entries(path)
        if not overwrite and any(_same_record(e, entry) for e in entries):
            return path
        entries = [e for e in entries if not _same_record(e, entry)]
        entries.append(entry)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            dir=os.path.dirname(path), prefix=".moe_ep_knob_cache."
        )
        from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION

        try:
            with os.fdopen(fd, "w") as f:
                json.dump(
                    {"version": KNOB_CACHE_VERSION, "entries": entries}, f, indent=1
                )
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
    except (OSError, TypeError, ValueError) as exc:
        warnings.warn(
            f"[moe_ep-knob-cache] could not write {path!r}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return path


@deprecated_aliases(
    apply_topk_in_fc1="apply_routing_weights_before_fc2",
    defer_topk_reduce="use_custom_finalize",
)
def resolve_knobs(
    *,
    dtype: str,
    world_size: int,
    hidden: int,
    intermediate: int,
    num_experts: int,
    topk: int,
    max_tokens: int,
    live_tokens: Optional[int] = None,
    combine_dtype: str = "bf16",
    enable_in_kernel_fc2_reduce: bool = False,
    apply_routing_weights_before_fc2: bool = False,
    use_custom_finalize: bool = False,
    use_cache: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """Pure-lookup knob resolution: cache hit, else built-in heuristic.

    Returns ``(knobs, source)`` where source is ``"cache"`` or ``"heuristic"``.
    ``use_cache=False`` selects the same fallback without reading the file.
    Cheap and deterministic — safe on the engine hot path (called once per
    buffer creation, never per forward).

    ``combine_dtype`` and ``enable_in_kernel_fc2_reduce`` describe the calling
    session, so resolution can never hand back a knob set the session's config
    would reject: the heuristic is built against them (see
    :func:`.tuner.default_knobs`) and the lookup only considers entries the
    session permits (see :func:`lookup_knobs`), so a cache populated with
    ``--allow-nondeterministic`` stays safe to share with sessions that need a
    reproducible combine.
    """
    if use_cache:
        cached = lookup_knobs(
            dtype=dtype,
            world_size=world_size,
            hidden=hidden,
            intermediate=intermediate,
            num_experts=num_experts,
            topk=topk,
            max_tokens=max_tokens,
            live_tokens=live_tokens,
            combine_dtype=combine_dtype,
            enable_in_kernel_fc2_reduce=enable_in_kernel_fc2_reduce,
            apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
            use_custom_finalize=use_custom_finalize,
        )
        if cached is not None:
            return cached, "cache"
    from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.pre_unification.tuner import (
        default_knobs,
    )

    # The cache keys on the precise element kind (``mxfp8_e4m3`` and
    # ``mxfp8_e5m2`` are separate compiles); the profiles are per kernel.
    if dtype.startswith("bf16_mxfp8"):
        heuristic_dtype = "bf16_mxfp8"
    elif dtype.startswith("mxfp8"):
        heuristic_dtype = "mxfp8"
    else:
        heuristic_dtype = dtype
    return (
        default_knobs(
            max_tokens,
            dtype=heuristic_dtype,
            combine_dtype=combine_dtype,
            enable_in_kernel_fc2_reduce=enable_in_kernel_fc2_reduce,
            experts_per_rank=num_experts // max(world_size, 1),
            hidden=hidden,
            num_total_experts=num_experts,
        ),
        "heuristic",
    )
