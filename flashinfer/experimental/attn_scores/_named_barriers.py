# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Named-barrier ranges for selective scoring kernels."""


class NamedBarrierPool:
    """Allocate contiguous named-barrier ranges within one kernel."""

    def __init__(self):
        # CTA-wide sync owns barrier 0; pipeline mbarriers use separate storage.
        self.available = [False] + [True] * 15

    def reserve(self, count: int) -> int:
        if count <= 0:
            raise ValueError("named-barrier count must be positive")
        for first in range(len(self.available) - count + 1):
            if all(self.available[first : first + count]):
                self.available[first : first + count] = [False] * count
                return first
        raise ValueError("not enough named barriers")
