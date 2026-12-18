# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Cache for Blackwell performance knobs.

Entries share the MoE EP cache file but use a distinct device namespace.
Operation attributes, hardware and compiler must match. Serving replay can
reuse compatible live-token buckets and full-capacity records from other capacities.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

from flashinfer.moe_ep.core.tuning import select_token_entries, token_bucket_sort_key
from flashinfer.moe_ep.shims.cutedsl_internal_wiring import snapshot_revision
from flashinfer.moe_ep.shims.sm100.cutedsl_megamoe.sources.tuning import (
    knob_keys,
    is_valid_sm100_knobs,
    sm100_genphase_candidates,
    sm100_standard_candidates,
)

_REVISION = "sm100-genphase-block-scaled-auto-v6"


def knob_cache_path() -> str | None:
    """Resolve the shared knob-cache path, or None when disabled by environment."""
    value = os.environ.get("FLASHINFER_MOE_EP_KNOB_CACHE", "")
    if value.strip().lower() in ("0", "off", "none", "disable", "disabled"):
        return None
    return os.path.expanduser(value or "~/.cache/flashinfer/moe_ep_knob_cache.json")


def device_identity() -> str:
    """Identify the current GPU and compiler stack for exact cache matching.

    Native target aliases normalize before DSL initialization so a fresh
    process can reuse prior tuning. Compiler options remain part of the key.
    """
    import torch
    from flashinfer.jit.cute_dsl_core import _get_cute_dsl_version

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    native_arch = f"sm_{props.major}{props.minor}a"
    compile_arch = os.environ.get("CUTE_DSL_ARCH", native_arch)
    if compile_arch == native_arch.removesuffix("a"):
        compile_arch = native_arch
    return json.dumps(
        dict(
            name=props.name,
            cc=[props.major, props.minor],
            sms=props.multi_processor_count,
            cuda=torch.version.cuda,
            torch=torch.__version__,
            dsl_stack=_get_cute_dsl_version(),
            compile_arch=compile_arch,
            compiler_options=os.environ.get("CUTE_DSL_COMPILER_OPT", ""),
            instrumentation=os.environ.get(
                "FLASHINFER_MEGAMOE_INSTRUMENTATION_TAG", ""
            ),
        ),
        sort_keys=True,
    )


def _key(config, device: str | None = None) -> dict:
    """Key operation attributes and capacity independently of rank and knobs."""
    spec = dataclasses.asdict(config)
    for name in ("rank", *knob_keys(config)):
        spec.pop(name)
    if spec.get("shared_expert") is None:
        spec.pop("shared_expert", None)
    if spec.get("provider") == "cutedsl_megamoe":
        spec.pop("provider")
    elif spec.get("provider") == "cutedsl_internal":
        # The snapshot is refreshed without a manual revision bump; records
        # made with older kernels must stop matching.
        spec["provider_revision"] = snapshot_revision()
    if getattr(config, "batch_invariant", False):
        from flashinfer.moe_ep.backends.mega.kernel.sm100.common.block_scaled_batch_invariant import (
            block_scaled_batch_invariant_version,
            block_scaled_batch_invariant_fingerprint,
        )

        spec["batch_invariant_version"] = block_scaled_batch_invariant_version(config)
        spec["batch_invariant_fingerprint"] = block_scaled_batch_invariant_fingerprint(
            config
        )
    else:
        for name in (
            "batch_invariant",
            "input_norm_const",
            "has_fc1_alpha",
            "has_fc2_alpha",
            "has_fc1_norm_const",
        ):
            spec.pop(name, None)
    return dict(
        backend_revision=_REVISION
        if config.kernel_variant == "genphase"
        else "sm100-standard-auto-v1",
        device=(
            "sm100-genphase:"
            if config.kernel_variant == "genphase"
            else "sm100-standard:"
        )
        + (device_identity() if device is None else device),
        problem=json.loads(json.dumps(spec)),
    )


def _read(path: str) -> dict:
    """Read a supported cache document, treating a missing file as an empty cache."""
    from flashinfer.moe_ep.core.tuning import KNOB_CACHE_VERSION

    try:
        data = json.loads(Path(path).read_text())
    except FileNotFoundError:
        return dict(version=KNOB_CACHE_VERSION, entries=[])
    if (
        not isinstance(data, dict)
        or data.get("version") != KNOB_CACHE_VERSION
        or not isinstance(data.get("entries"), list)
    ):
        raise ValueError("unsupported MoE EP knob-cache format")
    return data


def _without_capacity(key):
    """Compare replay contracts without changing the recorded workload."""
    if not isinstance(key, dict):
        return key
    result = dict(key)
    if "kernel" in result:
        result["kernel"] = _without_capacity(result["kernel"])
    if isinstance(result.get("problem"), dict):
        result["problem"] = {
            name: value
            for name, value in result["problem"].items()
            if name != "max_tokens_per_rank"
        }
    return result


def _matches(entry, key, *, allow_capacity_fallback=False):
    if not isinstance(entry, dict):
        return False
    if allow_capacity_fallback:
        entry, key = _without_capacity(entry), _without_capacity(key)
    return all(entry.get(name) == value for name, value in key.items())


def _entries(config, device=None, *, allow_capacity_fallback=False) -> list[dict]:
    """Find compatible entries; warn and ignore unreadable cache files."""
    path = knob_cache_path()
    if path is None:
        return []
    try:
        data = _read(path)
    except (ValueError, OSError) as exc:
        warnings.warn(
            f"Ignoring Blackwell knob cache: {exc}",
            RuntimeWarning,
            stacklevel=3,
        )
        return []
    key = _key(config, device)
    return [
        e
        for e in data["entries"]
        if _matches(e, key, allow_capacity_fallback=allow_capacity_fallback)
    ]


def _decode(entry, config, constraints=None):
    """Restore knob tuples and reject malformed or inadmissible cached values."""
    raw = entry.get("knobs")
    if not isinstance(raw, dict) or set(raw) != set(knob_keys(config)):
        return None
    knobs = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
    if constraints and any(knobs[k] != v for k, v in constraints.items()):
        return None
    try:
        return knobs if is_valid_sm100_knobs(knobs, config) else None
    except (TypeError, ValueError):
        return None


def live_token_buckets(config, *, constraints=None, device=None) -> list[int]:
    """List valid cached live-token counts for this capacity and device identity."""
    return sorted(
        {
            e["live_tokens"]
            for e in _entries(config, device)
            if type(e.get("live_tokens")) is int
            and 0 <= e["live_tokens"] <= config.max_tokens_per_rank
            and _decode(e, config, constraints) is not None
        }
    )


def _replay_sort_key(entry, live_tokens, capacity):
    return (
        token_bucket_sort_key(entry["problem"]["max_tokens_per_rank"], capacity),
        token_bucket_sort_key(entry["live_tokens"], live_tokens),
    )


def _replay_entries(entries, live_tokens, capacity):
    profiles = []
    for entry in entries:
        saved_capacity = entry.get("problem", {}).get("max_tokens_per_rank")
        count = entry.get("live_tokens")
        if (
            type(saved_capacity) is int
            and saved_capacity > 0
            and type(count) is int
            and 0 <= count <= saved_capacity
        ):
            profiles.append(
                {"max_tokens": saved_capacity, "live_tokens": count, "record": entry}
            )
    # Match Rubin: live buckets at exact capacity take precedence. Only
    # full-capacity records participate in the cross-capacity fallback.
    matches = select_token_entries(profiles, capacity, live_tokens)
    return sorted(
        (profile["record"] for profile in matches),
        key=lambda entry: _replay_sort_key(entry, live_tokens, capacity),
    )


def lookup_knobs(
    config,
    *,
    live_tokens=None,
    constraints=None,
    device=None,
    allow_replay_fallback=False,
):
    """Return exact knobs, optionally applying live-token and capacity replay fallback."""
    capacity = config.max_tokens_per_rank
    tokens = capacity if live_tokens is None else live_tokens
    entries = [
        entry
        for entry in reversed(
            _entries(config, device, allow_capacity_fallback=allow_replay_fallback)
        )
        if _decode(entry, config, constraints) is not None
    ]
    matches = (
        _replay_entries(entries, tokens, capacity)
        if allow_replay_fallback
        else (
            entry
            for entry in entries
            if type(entry.get("live_tokens")) is int and entry["live_tokens"] == tokens
        )
    )
    for entry in matches:
        knobs = _decode(entry, config, constraints)
        if knobs is not None:
            return knobs
    return None


def resolve_knobs(
    config,
    *,
    sm_count: int,
    live_tokens=None,
    constraints=None,
    device=None,
    use_cache=True,
    allow_replay_fallback=False,
) -> tuple[dict[str, Any], str]:
    """Return cached knobs or a heuristic, together with their source.

    Cache hits match capacity and live count unless replay fallback is enabled.
    ``use_cache=False`` starts from the heuristic for a fresh tuning sweep.
    """
    candidates = (
        sm100_genphase_candidates(
            config, sm_count=sm_count, live_tokens=live_tokens, constraints=constraints
        )
        if config.kernel_variant == "genphase"
        else sm100_standard_candidates(
            config, allow_nondeterministic=config.reduce_topk_in_kernel
        )
    )
    if use_cache:
        knobs = lookup_knobs(
            config,
            live_tokens=live_tokens,
            constraints=constraints,
            device=device,
            allow_replay_fallback=allow_replay_fallback,
        )
        if knobs is not None:
            return knobs, "cache"
    return candidates[0], "heuristic"


def record_knobs(
    knobs, config, *, live_tokens: int, p50_us: float, device=None
) -> bool:
    """Atomically preserve unrelated entries; cache I/O failure is nonfatal."""
    return write_record(
        make_record(
            knobs, config, live_tokens=live_tokens, p50_us=p50_us, device=device
        )
    )


def allows_nondeterministic(entry) -> bool:
    """Read the search permission, including older records with an IKR winner."""
    if "allow_nondeterministic" in entry:
        return entry["allow_nondeterministic"] is True
    knobs = entry.get("knobs")
    return isinstance(knobs, dict) and knobs.get("reduce_topk_in_kernel") is True


def make_record(
    knobs, config, *, live_tokens, p50_us, device=None, allow_nondeterministic=None
):
    if set(knobs) != set(knob_keys(config)) or not is_valid_sm100_knobs(knobs, config):
        raise ValueError("cannot cache invalid Blackwell knobs")
    if (
        type(live_tokens) is not int
        or not 0 <= live_tokens <= config.max_tokens_per_rank
    ):
        raise ValueError("live_tokens must be within workspace capacity")
    if not math.isfinite(p50_us) or p50_us <= 0:
        raise ValueError("p50_us must be finite and positive")
    uses_ikr = knobs.get("reduce_topk_in_kernel", False)
    if allow_nondeterministic is None:
        allow_nondeterministic = uses_ikr
    if uses_ikr and not allow_nondeterministic:
        raise ValueError("cannot cache in-kernel reduction without search permission")
    return dict(
        **_key(config, device),
        **({"allow_nondeterministic": True} if allow_nondeterministic else {}),
        live_tokens=live_tokens,
        knobs=knobs,
        p50_us=p50_us,
        source="max-rank-sampled-oracle",
    )


def write_record(entry, *, overwrite=True):
    """Publish the selected managed record to the compatibility file."""
    path = knob_cache_path()
    if path is None:
        return False
    identity = ("backend_revision", "device", "problem", "live_tokens")
    temporary = None
    try:
        import _flashinfer_filelock as filelock

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path + ".lock", "a") as lock:
            filelock.lock(lock.fileno())
            data = _read(path)

            def same_profile(saved):
                return (
                    isinstance(saved, dict)
                    and all(saved.get(k) == entry[k] for k in identity)
                    and allows_nondeterministic(saved) == allows_nondeterministic(entry)
                    and saved.get("timing_boundary", "kernel")
                    == entry.get("timing_boundary", "kernel")
                )

            if not overwrite and any(same_profile(saved) for saved in data["entries"]):
                return True
            data["entries"] = [
                saved for saved in data["entries"] if not same_profile(saved)
            ]
            data["entries"].append(entry)
            with tempfile.NamedTemporaryFile(
                mode="w", dir=Path(path).parent, prefix=".genphase-knobs-", delete=False
            ) as stream:
                temporary = stream.name
                json.dump(data, stream, indent=2, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            temporary = None
        return True
    except (ValueError, OSError) as exc:
        warnings.warn(
            f"Could not persist Blackwell knobs: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return False
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
