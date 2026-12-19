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

"""Persistent tuned-knob cache for the SM120 CuTeDSL MXFP4 x MXFP8 MegaMoE backend.

The offline tuner (``python -m flashinfer.moe_ep.tune --dtype sm120_mxfp4_mxfp8_cutedsl``)
times legal kernel/launch candidates for a model geometry and EP topology and writes the
fastest knobs into the shared ``FLASHINFER_MOE_EP_KNOB_CACHE`` JSON file (default
``~/.cache/flashinfer/moe_ep_knob_cache.json``, format ``KNOB_CACHE_VERSION``).

Workspace allocation reads the file once on rank 0 and broadcasts the resolved per-bucket
overrides across the EP control group — zero file I/O on ranks > 0 and zero per-call
overhead. Precedence is:
``explicit config.knobs`` > ``FLASHINFER_MOE_EP_KNOB_CACHE`` > built-in ``tuned_table.json`` > ``heuristic.py``.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import math
import os
import tempfile
import warnings
from typing import Any, Iterable, Optional

DTYPE = "sm120_mxfp4_mxfp8_cutedsl"
DECODE_REGIME_MAX_TOKENS = 256
_TUPLE_KNOBS = ("k1_tile", "k2_tile")
_KEY_FIELDS = (
    "device",
    "dtype",
    "variant",
    "world_size",
    "hidden",
    "intermediate",
    "num_experts",
    "topk",
    "topology",
)


def knob_cache_path() -> Optional[str]:
    """Resolved knob-cache file path, or ``None`` when the cache is disabled."""
    raw = os.environ.get("FLASHINFER_MOE_EP_KNOB_CACHE", "")
    if raw.strip().lower() in ("0", "off", "none", "disable", "disabled"):
        return None
    if raw:
        return os.path.expanduser(raw)
    return os.path.expanduser("~/.cache/flashinfer/moe_ep_knob_cache.json")


def topology_key(
    *,
    world_size: int,
    same_numa_peers: int,
    cross_numa_peers: int,
    num_sms: int,
    sm_min_partition: int = 8,
    sm_partition_alignment: int = 8,
) -> str:
    """Human-readable unique key for an EP peer topology and GPU SM partition geometry."""
    return (
        f"ep{int(world_size)}_same{int(same_numa_peers)}_cross{int(cross_numa_peers)}"
        f"_sms{int(num_sms)}_{int(sm_min_partition)}_{int(sm_partition_alignment)}"
    )


def current_device_name() -> str:
    import torch

    if torch.cuda.is_available():
        return torch.cuda.get_device_name(torch.cuda.current_device())
    return "cpu"


def _normalize_loaded_knobs(knobs: dict[str, Any]) -> dict[str, Any]:
    out = dict(knobs)
    for key in _TUPLE_KNOBS:
        if key in out and isinstance(out[key], list):
            out[key] = tuple(int(v) for v in out[key])
    return out


def _serialize_knobs(knobs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in knobs.items():
        if v is None:
            continue
        out[k] = list(v) if isinstance(v, tuple) else v
    return out


def _load_entries(path: str) -> list[dict[str, Any]]:
    from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION

    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        return []
    except (json.JSONDecodeError, OSError) as exc:
        warnings.warn(
            f"[moe_ep-knob-cache] unreadable cache {path!r} ({exc}); ignoring it.",
            RuntimeWarning,
            stacklevel=3,
        )
        return []
    if not isinstance(data, dict) or data.get("version") != KNOB_CACHE_VERSION:
        return []
    entries = data.get("entries", [])
    return (
        [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []
    )


def _key(**fields: Any) -> dict[str, Any]:
    key: dict[str, Any] = {"dtype": DTYPE, "variant": "default", **fields}
    if key.get("device") is None:
        key["device"] = current_device_name()
    missing = [f for f in _KEY_FIELDS if f not in key]
    if missing:
        raise TypeError(f"missing knob-cache key fields {missing}")
    return key


def _same_regime(a: int, b: int) -> bool:
    return (a <= DECODE_REGIME_MAX_TOKENS) == (b <= DECODE_REGIME_MAX_TOKENS)


def lookup_knobs(
    *,
    max_tokens: int,
    live_tokens: Optional[int] = None,
    **fields: Any,
) -> Optional[dict[str, Any]]:
    """Cached shim knob overrides for this deployment key, or ``None`` on a miss.

    Exact ``(max_tokens, live_tokens)`` matches win via :func:`select_token_entries`.
    When no exact ``max_tokens`` bucket exists, falls back to the nearest recorded anchor
    in log space within the same token regime (decode ``<= 256`` vs prefill ``> 256``)
    so prefill entries never leak into decode buckets or vice versa.
    """
    path = knob_cache_path()
    if path is None or max_tokens <= 0:
        return None
    from flashinfer.moe_ep.core.tuning import select_token_entries

    key = _key(**fields)
    matches = [
        e
        for e in _load_entries(path)
        if all(e.get(f) == key[f] for f in _KEY_FIELDS)
        and isinstance(e.get("knobs"), dict)
        and isinstance(e.get("max_tokens"), int)
        and e["max_tokens"] > 0
    ]
    if not matches:
        return None

    selected = select_token_entries(matches, max_tokens, live_tokens)
    exact = [e for e in selected if e["max_tokens"] == max_tokens]
    if exact:
        return _normalize_loaded_knobs(exact[-1]["knobs"])

    same_regime = [e for e in selected if _same_regime(e["max_tokens"], max_tokens)]
    if not same_regime:
        return None
    best = min(
        same_regime,
        key=lambda e: (
            abs(math.log(max_tokens) - math.log(e["max_tokens"])),
            e["max_tokens"],
        ),
    )
    return _normalize_loaded_knobs(best["knobs"])


def resolve_bucket_knobs(
    buckets: Iterable[int],
    *,
    control_group: Any = None,
    rank: int = 0,
    world_size: int = 1,
    **fields: Any,
) -> dict[int, dict[str, Any]]:
    """Resolve cached knobs for every compile bucket once on rank 0 and broadcast."""
    bucket_list = sorted({int(b) for b in buckets if int(b) > 0})
    resolved: dict[int, dict[str, Any]] = {}
    if rank == 0:
        for bucket in bucket_list:
            hit = lookup_knobs(max_tokens=bucket, world_size=world_size, **fields)
            if hit is not None:
                resolved[bucket] = hit

    if world_size > 1:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            box: list[Any] = [resolved if rank == 0 else None]
            if control_group is not None:
                src = dist.get_global_rank(control_group, 0)
                dist.broadcast_object_list(box, src=src, group=control_group)
            else:
                dist.broadcast_object_list(box, src=0)
            resolved = box[0] or {}
    return resolved


def record_knobs(
    knobs: dict[str, Any],
    *,
    max_tokens: int,
    live_tokens: Optional[int] = None,
    p50_us: Optional[float] = None,
    candidates_us: Optional[dict[str, float]] = None,
    routes_us: Optional[dict[str, float]] = None,
    **fields: Any,
) -> Optional[str]:
    """Upsert one tuned entry (exact key incl. ``max_tokens`` and ``live_tokens``); atomic write."""
    path = knob_cache_path()
    if path is None:
        return None
    live = int(max_tokens if live_tokens is None else live_tokens)
    entry: dict[str, Any] = {
        **_key(**fields),
        "max_tokens": int(max_tokens),
        "live_tokens": live,
        "knobs": _serialize_knobs(knobs),
        "p50_us": p50_us,
        "candidates_us": candidates_us,
        "routes_us": routes_us,
        "source": "autotune",
        "tuned_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    try:
        entries = [
            e
            for e in _load_entries(path)
            if not (
                all(e.get(f) == entry[f] for f in _KEY_FIELDS)
                and e.get("max_tokens") == entry["max_tokens"]
                and e.get("live_tokens", e.get("max_tokens")) == entry["live_tokens"]
            )
        ]
        entries.append(entry)
        directory = os.path.dirname(path) or "."
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".moe_ep_knob_cache.")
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


__all__ = [
    "DECODE_REGIME_MAX_TOKENS",
    "DTYPE",
    "current_device_name",
    "knob_cache_path",
    "lookup_knobs",
    "record_knobs",
    "resolve_bucket_knobs",
    "topology_key",
]
