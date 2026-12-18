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

"""Shared compile-time numerical tuning contract for PrimTS attention APIs.

Host-only module (no ``torch`` or ``cutlass`` imports) to preserve PrimTS
top-level import isolation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
import struct
from typing import Any, Optional

DEFAULT_SOFTMAX_RESCALE_THRESHOLD_LOG2: float = 0.0
MAX_SOFTMAX_RESCALE_THRESHOLD_LOG2_E4M3: float = 8.0
MAX_SOFTMAX_RESCALE_THRESHOLD_LOG2_FP16: float = 8.0
MAX_SOFTMAX_RESCALE_THRESHOLD_LOG2_BF16: float = 32.0


@dataclass(frozen=True)
class AttentionTuning:
    """Optional compile-time numerical tuning for PrimTS attention kernels.

    Fields specialize the compiled kernel. Passing ``None`` or leaving fields
    as ``None`` selects the exact default policy (``0.0``).

    Attributes:
        softmax_rescale_threshold_log2: Maximum log2-unit row-maximum increase
            for which an eligible kernel stage may defer online-softmax anchor
            updates and skip rescaling the running ``O`` accumulator. ``None``
            and ``0.0`` keep exact online-softmax rescaling (unchanged-max
            identity skips remain active). Bounds depend on the effective
            ``P`` MMA dtype: ``[0, 8]`` for FP8 E4M3 and FP16 ``P``, and
            ``[0, 32]`` for BF16 ``P``. For FP8 E4M3 ``P``, positive values
            quantize ``P`` at ``448 * 2**-T`` instead of ``448``. Schedules
            without deferred-anchor support (such as FMHA Swaps-MMA-AB) keep
            exact rescaling.
        fp8_probability_residual: Also feed the E5M2 rounding residual of the
            E4M3 ``P`` to the PV MMA for tiles with subnormal (or flushed) E4M3
            ``P``. Only the SM107 96-head row-persistent sparse MLA schedule uses
            it; the split-KV schedules of a sparse plan that schedule could serve
            run exact (``T = 0``) instead, and other plans and operations ignore
            it. A threshold of ``T`` binades moves the E4M3 window down by ``T``,
            which costs peaked rows their small probabilities; the residual keeps
            them at E5M2 precision (down to ``P = 2**-16``, on the scale where the
            anchor's ``P`` is ``448 * 2**-T``) instead of flushing them, while
            ``O`` is rescaled only when a row maximum grows by more than ``T``
            (measured on peaked inputs at ``T = 8``: a lower maximum error than
            exact rescaling). With ``T = 0`` (exact
            rescaling) the residual also selects that schedule: it applies each
            rescale inside a block-scaled PV MMA instead of rescaling ``O``
            (integer anchors; the residual is added for tiles with dominant
            keys); measured on peaked inputs, its maximum error is lower than the
            exact path's. ``T = 0`` alone keeps the other schedules.
    """

    softmax_rescale_threshold_log2: Optional[float] = None
    fp8_probability_residual: bool = False


# Backward-compatible alias preserved for MLA decode callers.
MLAAttentionTuning = AttentionTuning


def _normalize_p_dtype_name(p_dtype: Any) -> str:
    """Normalize string, torch.dtype, or cutlass dtype objects to a canonical key."""
    if isinstance(p_dtype, str):
        raw = p_dtype.strip().lower()
    else:
        name = getattr(p_dtype, "__name__", None)
        raw = (name if isinstance(name, str) else str(p_dtype)).strip().lower()
    if raw.startswith("torch."):
        raw = raw[len("torch.") :]
    if raw in ("e4m3", "fp8", "fp8_e4m3", "float8_e4m3fn", "float8e4m3fn"):
        return "e4m3"
    if raw in ("fp16", "half", "float16"):
        return "fp16"
    if raw in ("bf16", "bfloat16"):
        return "bf16"
    raise ValueError(f"unsupported P dtype={p_dtype!r}")


def max_softmax_rescale_threshold_log2(p_dtype: Any) -> float:
    """Return the largest legal ``softmax_rescale_threshold_log2`` per P dtype."""
    key = _normalize_p_dtype_name(p_dtype)
    if key == "e4m3":
        return MAX_SOFTMAX_RESCALE_THRESHOLD_LOG2_E4M3
    if key == "fp16":
        return MAX_SOFTMAX_RESCALE_THRESHOLD_LOG2_FP16
    if key == "bf16":
        return MAX_SOFTMAX_RESCALE_THRESHOLD_LOG2_BF16
    raise ValueError(f"unsupported P dtype={p_dtype!r}")


def canonicalize_softmax_rescale_threshold_log2(
    threshold: object,
    *,
    p_dtype: Any,
) -> float:
    """Validate ``softmax_rescale_threshold_log2`` and return its float32 value.

    ``None`` and any zero (including ``-0.0``) return canonical ``0.0``.
    Positive values are rounded to float32 to match device comparisons and
    coalesce identical compiled kernels.
    """
    if threshold is None:
        return DEFAULT_SOFTMAX_RESCALE_THRESHOLD_LOG2
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise TypeError("softmax_rescale_threshold_log2 must be a real number")
    try:
        value = float(threshold)
    except OverflowError:
        value = math.inf
    if value == 0.0:
        return DEFAULT_SOFTMAX_RESCALE_THRESHOLD_LOG2
    key = _normalize_p_dtype_name(p_dtype)
    bound = max_softmax_rescale_threshold_log2(key)
    if not math.isfinite(value) or value < 0.0 or value > bound:
        raise ValueError(
            "softmax_rescale_threshold_log2 must be a finite number in "
            f"[0, {bound:g}] for {key} P"
        )
    canonical = struct.unpack("<f", struct.pack("<f", value))[0]
    if not math.isfinite(canonical) or canonical == 0.0:
        raise ValueError(
            "softmax_rescale_threshold_log2 must be 0 or at least the smallest "
            "positive float32"
        )
    return canonical


def resolve_attention_tuning(
    tuning: Optional[AttentionTuning],
    *,
    p_dtype: Any,
    legacy_softmax_rescale_threshold_log2: object = None,
) -> float:
    """Extract and canonicalize ``softmax_rescale_threshold_log2`` from tuning."""
    if tuning is not None and not isinstance(tuning, AttentionTuning):
        raise TypeError(
            f"tuning must be an AttentionTuning or None, got {type(tuning).__name__}"
        )
    if tuning is not None and legacy_softmax_rescale_threshold_log2 is not None:
        raise ValueError(
            "Pass either tuning or softmax_rescale_threshold_log2, not both"
        )
    raw = (
        legacy_softmax_rescale_threshold_log2
        if legacy_softmax_rescale_threshold_log2 is not None
        else (None if tuning is None else tuning.softmax_rescale_threshold_log2)
    )
    return canonicalize_softmax_rescale_threshold_log2(raw, p_dtype=p_dtype)


def format_softmax_rescale_threshold_trace_parts(
    softmax_rescale_threshold_log2: float,
) -> tuple[str, list[str], str]:
    """Return ``(name_suffix, tags, description_note)`` for a bound trace."""
    threshold_value = canonicalize_softmax_rescale_threshold_log2(
        softmax_rescale_threshold_log2,
        p_dtype="bf16",
    )
    if threshold_value == 0.0:
        return "", [], ""
    threshold_text = next(
        text
        for text in (f"{threshold_value:.{digits}g}" for digits in range(1, 10))
        if struct.unpack("<f", struct.pack("<f", float(text)))[0] == threshold_value
    )
    threshold_suffix = "_rescale_thr" + threshold_text.replace(".", "p").replace(
        "-", "m"
    ).replace("+", "")
    threshold_tags = [f"softmax_rescale_threshold_log2:{threshold_text}"]
    threshold_note = (
        " The plan sets softmax_rescale_threshold_log2="
        f"{threshold_text}, so O rescales are skipped while a K tile raises "
        "a row maximum by at most that many binades."
    )
    return threshold_suffix, threshold_tags, threshold_note
