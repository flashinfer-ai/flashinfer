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

"""SM90 (Hopper) experimental backend for :func:`flashinfer.mamba.ssd_combined_fwd`:
Mamba2 SSD chunked prefill. See README.md; tracking issue
flashinfer-ai/flashinfer#9563.

This package init stays import-light (no JIT or kernel imports at load time) so
that probing :mod:`.support` never imports :mod:`.runtime` or :mod:`.jit`.
"""

from __future__ import annotations

import importlib

_RUNTIME_EXPORTS = (
    "bmm_cb",
    "chunk_cumsum",
    "chunk_scan",
    "chunk_state",
    "pass_state",
    "sm90_ssd_combined_fwd",
)

__all__ = [*_RUNTIME_EXPORTS]


def __getattr__(name: str):
    if name in _RUNTIME_EXPORTS:
        runtime = importlib.import_module(".runtime", __name__)
        value = getattr(runtime, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_RUNTIME_EXPORTS))
