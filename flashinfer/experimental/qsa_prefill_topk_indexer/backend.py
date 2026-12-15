# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""SM107 backend of :func:`flashinfer.qsa.qsa_prefill_topk_indexer`: the
loader cache, the torch custom-op registration, and the backend support
check. Shared validation and backend selection stay in the core entry point."""

import functools
import os
from types import SimpleNamespace
from typing import Optional

import torch

from ...qsa import QSA_INDEXER_BLOCK_TOPK
from ...utils import (
    get_compute_capability,
    register_custom_op,
    register_fake_op,
)
from .jit import gen_qsa_prefill_topk_indexer_module

# Kill switch: FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1 guarantees the
# specialized kernel is never dispatched. This op has no other implementation
# in FlashInfer, so the core entry point then raises NotImplementedError.
_SPECIALIZED_KILL_SWITCH = "FLASHINFER_SPECIALIZED_KERNEL_DISABLE"


@functools.cache
def _get_qsa_prefill_topk_indexer_module():
    module = gen_qsa_prefill_topk_indexer_module().build_and_load()

    @register_custom_op(
        "flashinfer::qsa_prefill_topk_indexer", mutates_args=("selected", "scratch")
    )
    def _qsa_prefill_topk_indexer(
        selected: torch.Tensor,
        q: torch.Tensor,
        compressed_keys: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        query_positions: torch.Tensor,
        sequence_lengths_for_rows: torch.Tensor,
        max_row_keys: int,
        scratch: torch.Tensor,
    ) -> None:
        module.run(
            q,
            compressed_keys,
            row_starts,
            row_ends,
            query_positions,
            sequence_lengths_for_rows,
            max_row_keys,
            scratch,
            selected,
        )

    @register_fake_op("flashinfer::qsa_prefill_topk_indexer")
    def _fake_qsa_prefill_topk_indexer(
        selected: torch.Tensor,
        q: torch.Tensor,
        compressed_keys: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        query_positions: torch.Tensor,
        sequence_lengths_for_rows: torch.Tensor,
        max_row_keys: int,
        scratch: torch.Tensor,
    ) -> None:
        pass

    return SimpleNamespace(
        run=_qsa_prefill_topk_indexer, scratch_bytes=module.scratch_bytes
    )


def unservable_reason(
    q: torch.Tensor,
    compressed_keys: torch.Tensor,
    max_row_keys: int,
    *,
    explicit: bool,
    longest_request_rows: Optional[int] = None,
) -> Optional[str]:
    """Why the "specialized" backend does not serve this call, or None.

    GPU-free guards first (the kill switch), then the device guard, then, for
    ``backend="auto"`` only, the measured performance gate. An explicit
    ``backend="specialized"`` request skips the performance gate. Contract
    violations (dtype / geometry / contiguity) are caller errors and raise
    ValueError in the core entry point's shared validation instead.
    """
    if os.environ.get(_SPECIALIZED_KILL_SWITCH) == "1":
        return f"{_SPECIALIZED_KILL_SWITCH}=1 disables the specialized kernel"
    cc = get_compute_capability(q.device)
    if cc != (10, 7):
        return f"specialized kernel targets SM107 only; device is sm{cc[0]}{cc[1]}"
    if not explicit:
        return auto_gate_reason(
            q.shape[0],
            compressed_keys.shape[0],
            max_row_keys,
            longest_request_rows,
            fp8=q.dtype == torch.float8_e4m3fn,
        )
    return None


# backend="auto" gate, from per-shape timing against the serving stack's own
# indexer on SM107 (eager and CUDA-graph replay). The kernel won on every
# measured call with at least 512 rows, and on every measured call where no
# row sees more than 512 blocks (nothing is scored then). Calls with fewer
# rows over longer contexts were slower under graph replay, or only on par,
# for part of that region, so "auto" leaves them to the caller. FP8 inputs pay
# a widening copy per call, and a call whose sampled thresholds come out too
# high scores a split twice (data dependent, up to about 1.5x); between 512
# and 1024 rows the FP8 margin does not cover both, so their row threshold is
# higher.
AUTO_GATE_MIN_ROWS = 512
AUTO_GATE_MIN_ROWS_FP8 = 1024
AUTO_GATE_MAX_ROW_KEYS_ANY_ROWS = 512
_TOKENS_PER_BLOCK = 4


def auto_gate_reason(
    rows: int,
    num_keys: int,
    max_row_keys: int,
    longest_request_rows: Optional[int] = None,
    *,
    fp8: bool = False,
) -> Optional[str]:
    """Performance gate of ``backend="auto"``; None inside the gate.

    The kernel wins when no row sees more than 512 blocks, or when the request
    with the longest context brings at least 512 rows. That request's row count
    is not an input, so the gate uses a lower bound of it: a request with
    ``max_row_keys`` blocks ends at token ``4 * max_row_keys``, the other
    requests hold ``num_keys - max_row_keys`` blocks, and every block of
    another request that is not one of its rows is cached prefix, so
    ``rows - 4 * (num_keys - max_row_keys)`` rows at least belong to the
    longest request. For a single request this is ``rows``. A caller that
    knows the count passes it as ``longest_request_rows``. FP8 inputs need
    1024 such rows instead of 512.
    """
    if max_row_keys <= AUTO_GATE_MAX_ROW_KEYS_ANY_ROWS:
        return None
    if longest_request_rows is not None:
        longest_rows, how = longest_request_rows, "has"
    else:
        longest_rows = rows - _TOKENS_PER_BLOCK * max(num_keys - max_row_keys, 0)
        how = "is only known to have"
    min_rows = AUTO_GATE_MIN_ROWS_FP8 if fp8 else AUTO_GATE_MIN_ROWS
    if longest_rows >= min_rows:
        return None
    return (
        f"outside the measured auto gate: max_row_keys={max_row_keys} > "
        f"{AUTO_GATE_MAX_ROW_KEYS_ANY_ROWS} and the longest request {how} "
        f"{max(longest_rows, 0)} < {min_rows} of the {rows} rows "
        f"(num_keys={num_keys})"
    )


def run(
    selected: torch.Tensor,
    q: torch.Tensor,
    compressed_keys: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths_for_rows: torch.Tensor,
    max_row_keys: int,
) -> None:
    module = _get_qsa_prefill_topk_indexer_module()
    if q.dtype == torch.float8_e4m3fn and max_row_keys > QSA_INDEXER_BLOCK_TOPK:
        # FP8 indexer caches: widen to the kernel's BF16 operands. The cast is
        # exact (every e4m3 value is a BF16 value), runs on the caller's
        # stream, and is captured by a CUDA graph like the kernel itself. When
        # no row sees more than 512 blocks nothing is scored and the kernel
        # reads neither tensor, so they are passed through as they are.
        q = q.to(torch.bfloat16)
        compressed_keys = compressed_keys.to(torch.bfloat16)
    # Candidate-list workspace, sized from the shapes alone. It is allocated
    # per call through torch so that it follows the caller's allocator, stream
    # and CUDA-graph capture; nothing is cached inside the extension.
    scratch_bytes = int(module.scratch_bytes(q.shape[0], max_row_keys))
    scratch = torch.empty(
        max(1, (scratch_bytes + 7) // 8), dtype=torch.int64, device=q.device
    )
    module.run(
        selected,
        q,
        compressed_keys,
        row_starts,
        row_ends,
        query_positions,
        sequence_lengths_for_rows,
        max_row_keys,
        scratch,
    )
