# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SMEM lifetime overlay for sequential stages of one SM90 persistent kernel."""
import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import AddressSpace


class OverlaySmemAllocator:
    """Allocate stage-private views from a caller-owned, CTA-shared byte span.

    The caller must drain every asynchronous operation and join the CTA before
    another stage reuses the data span. Pass a distinct control_base for every
    stage: live mbarriers cannot be reinitialized or repurposed without
    invalidation. No extra shared memory is allocated here.
    """
    def __init__(self, base, capacity=232448, control_base=None, control_capacity=2048):
        self.base = base
        self.capacity = capacity
        self.used = 0
        self.control_base=control_base
        self.control_capacity=control_capacity
        self.control_used=0

    def allocate(self, size_or_type, byte_alignment=1):
        if isinstance(size_or_type, int):
            size = size_or_type
            cls = None
        elif isinstance(size_or_type, cute.struct):
            size = size_or_type.__sizeof__()
            byte_alignment = max(byte_alignment, size_or_type.__alignof__())
            cls = size_or_type
        else:
            size = size_or_type.width // 8
            byte_alignment = max(byte_alignment, size)
            cls = None
        if cls is not None and self.control_base is not None:
            offset=(self.control_used+byte_alignment-1)//byte_alignment*byte_alignment
            self.control_used=offset+size
            if self.control_used>self.control_capacity:
                raise ValueError(f'Stage control needs {self.control_used} B, capacity {self.control_capacity}')
            ptr=cute.make_ptr(cutlass.Int8,self.control_base.toint()+offset,AddressSpace.smem,assumed_align=byte_alignment)
            return cls(ptr)
        offset = (self.used + byte_alignment - 1) // byte_alignment * byte_alignment
        self.used = offset + size
        if self.used > self.capacity:
            raise ValueError(f"Stage needs {self.used} shared bytes, capacity is {self.capacity}")
        ptr = cute.make_ptr(cutlass.Int8, self.base.toint() + offset, AddressSpace.smem,
                            assumed_align=byte_alignment)
        return cls(ptr) if cls is not None else ptr

    def allocate_tensor(self, element_type, layout, byte_alignment=1, swizzle=None):
        byte_alignment = max(byte_alignment, element_type.width // 8)
        ptr = self.allocate(cute.cosize(layout) * element_type.width // 8, byte_alignment)
        return cute.make_tensor(cute.recast_ptr(ptr, swizzle, dtype=element_type), layout)
