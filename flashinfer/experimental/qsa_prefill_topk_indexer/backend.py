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
    with the longest context brings at least 512 rows (1024 for FP8 inputs).
    That request's row count is not an input of the kernel and cannot be
    bounded from ``rows``, ``num_keys`` and ``max_row_keys``: a request shorter
    than one block has rows but no keys, and ``max_row_keys`` may be a loose
    bound. The caller therefore passes it as ``longest_request_rows``: the row
    count of the request with the greatest actual visible-block count (for a
    single request it is ``rows``). Without it a call whose rows can see more
    than 512 blocks is outside the gate.
    """
    if max_row_keys <= AUTO_GATE_MAX_ROW_KEYS_ANY_ROWS:
        return None
    min_rows = AUTO_GATE_MIN_ROWS_FP8 if fp8 else AUTO_GATE_MIN_ROWS
    if longest_request_rows is None:
        return (
            f"outside the measured auto gate: max_row_keys={max_row_keys} > "
            f"{AUTO_GATE_MAX_ROW_KEYS_ANY_ROWS} and longest_request_rows was not "
            f"given, so the longest request is not known to have {min_rows} of "
            f"the {rows} rows (num_keys={num_keys})"
        )
    if longest_request_rows >= min_rows:
        return None
    return (
        f"outside the measured auto gate: max_row_keys={max_row_keys} > "
        f"{AUTO_GATE_MAX_ROW_KEYS_ANY_ROWS} and the longest request has "
        f"{longest_request_rows} < {min_rows} of the {rows} rows "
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
    if q.dtype == torch.float8_e4m3fn:
        if max_row_keys > QSA_INDEXER_BLOCK_TOPK:
            # FP8 indexer caches: widen to the kernel's BF16 operands. The
            # cast is exact (every e4m3 value is a BF16 value), runs on the
            # caller's stream, and is captured by a CUDA graph like the
            # kernel itself.
            q = q.to(torch.bfloat16)
            compressed_keys = compressed_keys.to(torch.bfloat16)
        else:
            # max_row_keys <= 512: nothing is scored and the kernel reads
            # neither tensor, so no copy is made. They cross the native
            # boundary as zero-copy byte views, because tensor exchange is
            # not available for the FP8 dtype on every supported stack.
            q = q.view(torch.uint8)
            compressed_keys = compressed_keys.view(torch.uint8)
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
