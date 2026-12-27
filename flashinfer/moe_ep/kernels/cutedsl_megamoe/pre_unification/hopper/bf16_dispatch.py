# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Receive-side row quantization; transport retains the original BF16 pool."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass.cute.typing import AddressSpace

from ..common.megamoe_constants import Fp8E4M3RcpLimit
from .bf16_dispatch_helpers import _max_bf16x2, _bits_as_f32
from ..common.moe_utils import cvt_f32x4_to_f8x4_pack_i32, fmax


class Bf16DispatchRowQuant:
    def __init__(self, hidden, scale_stride, fp8_offset):
        if hidden <= 0 or hidden % 128 or scale_stride < hidden // 128:
            raise ValueError("BF16 dispatch requires aligned 1x128 blocks")
        self.hidden = hidden
        self.scale_stride = scale_stride
        self.fp8_offset = fp8_offset

    @cute.jit
    def __call__(self, smem, raw_pool, scales, row, lane):
        output = cute.make_ptr(cutlass.Int32,
            raw_pool.iterator.toint() + Int64(self.fp8_offset) + Int64(row) * Int64(self.hidden),
            AddressSpace.gmem, assumed_align=16)
        sf = cute.make_ptr(Float32,
            scales.iterator.toint() + Int64(row) * Int64(self.scale_stride * 4),
            AddressSpace.gmem, assumed_align=16)
        # Four independent 128-element blocks per warp. Each eight-lane group loads
        # sixteen BF16 values per lane with vector LDS; amax needs no FP32
        # promotion. Only scaling/rounding uses FP32, exactly as before.
        group, local = lane // Int32(8), lane % Int32(8)
        for pair in cutlass.range((self.hidden // 128 + 3) // 4):
            block = pair * Int32(4) + group
            words = cute.make_rmem_tensor(8, cutlass.Uint32)
            words.fill(0)
            if block < Int32(self.hidden // 128):
                src_ptr = cute.make_ptr(cutlass.Uint32, smem.toint() + Int64(block) * Int64(256) + Int64(local) * Int64(32), AddressSpace.smem, assumed_align=16)
                src = cute.make_tensor(src_ptr, cute.make_layout(8))
                cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Uint32, num_bits_per_copy=128), src, words)
            maximum = cutlass.Uint32(0)
            for i in cutlass.range_constexpr(8):
                maximum = _max_bf16x2(maximum, words[i] & cutlass.Uint32(0x7fff7fff))
            # All 32 lanes participate, including masked groups when
            # hidden has an odd number of blocks; XOR stays within each group.
            for offset in cutlass.range_constexpr(3):
                maximum = _max_bf16x2(maximum, cute.arch.shuffle_sync_bfly(maximum, 1 << offset))
            amax = fmax(_bits_as_f32(maximum << cutlass.Uint32(16)),
                        _bits_as_f32(maximum & cutlass.Uint32(0xffff0000)))
            scale = fmax(amax * Float32(Fp8E4M3RcpLimit), Float32(1.0e-30))
            reciprocal = Float32(1.0) / scale
            elems = cute.recast_tensor(words, cutlass.BFloat16)
            values = cute.make_rmem_tensor(4, Float32)
            packed = cute.make_rmem_tensor(4, cutlass.Int32)
            for packet in cutlass.range_constexpr(4):
                for i in cutlass.range_constexpr(4):
                    values[i] = Float32(elems[packet * 4 + i]) * reciprocal
                packed[packet] = cvt_f32x4_to_f8x4_pack_i32(values, cutlass.Float8E4M3FN)
            if block < Int32(self.hidden // 128):
                dst_ptr = cute.make_ptr(cutlass.Int32, output.toint() + Int64(block) * Int64(128) + Int64(local) * Int64(16), AddressSpace.gmem, assumed_align=16)
                dst = cute.make_tensor(dst_ptr, cute.make_layout(4))
                cute.copy(cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128), packed, dst)
                if local == Int32(0):
                    sf[block] = scale
        # As with the existing dispatch SF stores, order all lanes before
        # the caller's GPU release-counter publication. GEMM waits with GPU
        # acquire; the warp barrier makes every producer lane precede it.
        cute.arch.sync_warp()
