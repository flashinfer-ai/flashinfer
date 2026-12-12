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

"""Pure-Python canonical cache-key hashing helpers for CuTe-DSL MoE."""

from __future__ import annotations

import enum
import functools
import hashlib
import json
import struct
from typing import Any, Optional, Sequence, Tuple


def _encode_cache_value(value: Any) -> Any:
    """Encode a compile-time parameter into a typed, JSON-serializable structure."""
    if value is None:
        return ["none"]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, int):
        return ["int", value]
    if isinstance(value, float):
        # Preserve exact IEEE-754 bits (-0.0 vs +0.0, +/-inf, NaN).
        return ["float", struct.pack("!d", value).hex()]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, enum.Enum):
        return [
            "enum",
            f"{type(value).__module__}.{type(value).__qualname__}.{value.name}",
        ]
    if isinstance(value, type):
        return ["type", f"{value.__module__}.{value.__qualname__}"]
    if isinstance(value, (tuple, list)):
        return ["seq", [_encode_cache_value(item) for item in value]]
    if isinstance(value, dict):
        return [
            "dict",
            [
                [str(k), _encode_cache_value(v)]
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            ],
        ]
    return ["obj", f"{type(value).__module__}.{type(value).__qualname__}", str(value)]


def canonical_cache_digest(payload: dict[str, Any]) -> str:
    """Return a deterministic 64-char hex SHA-256 digest for a compile key dict."""
    encoded = json.dumps(_encode_cache_value(payload), separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@functools.cache
def _hash_source_files_cached(key_files: Tuple[str, ...], strict: bool) -> str:
    del strict  # Keyed on strictness so toggling the env var recomputes.
    from flashinfer.jit._cute_dsl_source import _hash_source_files

    return _hash_source_files(key_files)


def cached_source_sha256(key_files: Sequence[str]) -> Optional[str]:
    """Memoize ``_hash_source_files(key_files)`` once per process.

    Returns ``None`` on error so ``build_and_load_cute_dsl_kernel`` falls back
    to its standard warning and cache-bypass path.
    """
    from flashinfer.jit._cute_dsl_source import cute_dsl_strict_cache_key

    try:
        return _hash_source_files_cached(tuple(key_files), cute_dsl_strict_cache_key())
    except (OSError, TypeError, SyntaxError, ValueError):
        return None
