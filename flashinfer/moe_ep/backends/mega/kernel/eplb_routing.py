# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Map logical routes to physical experts and record their load on the GPU."""

from functools import cache


@cache
def _eplb_mapper():
    import cutlass.cute as cute
    from cutlass import Int32, Int64, Uint32

    @cute.jit
    def map_and_record(logical, row, table, counts, loads, record, live):
        logical = Int64(logical)
        physical = Int32(-1)
        if (logical >= 0) & (logical < table.shape[0]):
            replicas = Int64(counts[logical])
            if (replicas > 0) & (replicas <= table.shape[1]):
                hashed = Uint32(row) * Uint32(2654435769)
                replica = Int32(hashed % Uint32(replicas))
                slot = Int64(table[logical, replica])
                if (slot >= 0) & (slot < loads.shape[0]):
                    physical = Int32(slot)
        if record[0] & (row < live[0]) & (physical >= 0):
            cute.arch.atomic_add(
                loads.iterator + physical, Int32(1), sem="relaxed", scope="gpu"
            )
        return physical

    return map_and_record
