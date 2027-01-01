# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""State series of the stateless call: ``chunk_gated_delta_rule(..., batch_invariant=True, train_states=<buffer>)``.

The same launch as the stateless call, with the state every 64-token chunk of every sequence starts from stored in
``train_states``, a caller-owned fp32 buffer ``[slots, HV, 128, 128]`` with at least :func:`training_state_slots`
rows. It is the one term a backward cannot rebuild from the inputs of one chunk without re-running the state scan.
The row layout is the one cuDNN's GDN backward takes as ``state_checkpoints`` at a 64-token cadence: per sequence,
in order, the zero state its first chunk starts from, then the state after each 64 tokens short of its end. A state
is ``[HV, 128 (value), 128 (key)]``, one per v head. No pool is read or written and the rows are unchanged.
"""

from __future__ import annotations

from typing import List, Sequence

from .spec import CHUNK


def training_state_slots(seq_lens: Sequence[int]) -> int:
    """Rows ``train_states`` needs for sequences of these lengths: one per chunk, ``(n - 1) // 64 + 1`` for a
    sequence of ``n`` tokens."""
    return max(1, sum((int(n) - 1) // CHUNK + 1 for n in seq_lens))


def training_state_rows(seq_lens: Sequence[int]) -> List[List[int]]:
    """Per sequence, its ``train_states`` rows in order: row ``j`` holds the state its chunk ``j`` starts from, the
    zero state for ``j = 0`` and the state after its first ``64 * j`` tokens otherwise."""
    rows, used = [], 0
    for n in seq_lens:
        chunks = (int(n) - 1) // CHUNK + 1
        rows.append(list(range(used, used + chunks)))
        used += chunks
    return rows
