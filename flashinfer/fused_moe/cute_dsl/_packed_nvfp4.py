"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""Packed NVFP4 projections for SM107.

Each 128-row by 256-channel panel contains 128 rows of packed data
followed by 16 rows of block scales, all 128 bytes wide. This lets one
tensor copy stage both operands of an activation panel (values and scales).
FC1 writes this layout directly for FC2, which reuses a panel for two
adjacent 128-column products.
"""
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import tvm_ffi
from cutlass._mlir.dialects import llvm as cutlass_llvm
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.experimental import primitives as prims
from cutlass.experimental.cuda.tensor_map import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapL2Promotion,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from .blackwell.blockscaled_contiguous_gather_grouped_gemm_act_fusion import (
    _div_full_f32,
    _tanh_approx_f32,
    _round_to_bf16x2,
)


@cute.kernel
def _pack(
    x: cute.Tensor,
    sf: cute.Tensor,
    mapping: cute.Tensor,
    limits: cute.Tensor,
    active: cute.Tensor,
    routes: cute.Tensor,
    gains: cute.Tensor,
    weights: cute.Tensor,
    a: cute.Tensor,
    topk: cutlass.Int32,
):
    # One warp gathers a routed row. Padding in moe_sort is unspecified.
    lane = cute.arch.lane_idx()
    start = cute.arch.block_idx()[0] * 8 + cute.arch.warp_idx()
    for row in cutlass.range(start, active[0] * 128, cute.arch.grid_dim()[0] * 8):
        tile = row // 128
        route = cutlass.select_(row < limits[tile], mapping[row], cutlass.Int32(-1))
        # Read each weight once instead of chasing the mapping for every FC1 column.
        if lane == 0:
            routes[row] = route
            gains[row] = weights[cutlass.max(route, 0)]
        token = cutlass.max(route, 0) // topk
        for k in cutlass.range_constexpr(6):
            a[((tile * 6 + k) * 144 + row % 128) * 32 + lane] = x[
                token * 192 + k * 32 + lane
            ]
        if lane < 24:
            # Store scale words in the order seen after the TMA 128-byte swizzle.
            index = (lane % 4) * 128 + (row % 32) * 4 + (row % 128) // 32
            swizzled = index ^ (((index // 32) % 8) * 4)
            a[((tile * 6 + lane // 4) * 144 + 128) * 32 + swizzled] = sf[
                token * 24 + lane
            ]


@cute.jit
def _load_scales(addr, dst):
    with cute.arch.elect_one():
        for j in cutlass.range_constexpr(4):
            # Four 32x128-bit copies broadcast the scale factors to all four warps.
            desc = (
                (cutlass.Uint64(cutlass.Uint32(addr + 512 * j)) >> 4)
                & cutlass.Uint64(0x3FFF)
            ) | cutlass.Uint64(0x400800000000)
            ptr = prims.make_tmem_ptr(cutlass.Int32(dst + 4 * j), cutlass.Int32)
            prims.tcgen05_cp(
                prims.Tcgen05CpShape.SHAPE_32X128B,
                ptr,
                desc,
                group=prims.CTAGroup.CTA_1,
                multicast=prims.Tcgen05CpMulticast.WARPX4,
            )


@cute.jit
def _multiply(lhs, rhs, offset, acc, sa, sb, kk):
    # Matrix descriptors for K-major 128-byte swizzled operands.
    a_lo = cute.arch.make_warp_uniform(cutlass.Int32(((lhs >> 4) & 0x3FFF) + offset))
    b_lo = cute.arch.make_warp_uniform(cutlass.Int32(((rhs >> 4) & 0x3FFF) + offset))
    a = cutlass.Uint64(cutlass.Uint32(a_lo)) | (cutlass.Uint64(0x40004040) << 32)
    b = cutlass.Uint64(cutlass.Uint32(b_lo)) | (cutlass.Uint64(0x40004040) << 32)
    if prims.elect_sync():
        for half in cutlass.range_constexpr(2):
            accumulate = cutlass.Int32((kk + half) != 0)
            cutlass_llvm.inline_asm(
                res=None,
                operands_=[
                    acc.ir_value(),
                    (a + 4 * half).ir_value(),
                    (b + 4 * half).ir_value(),
                    cutlass.Uint32(0x08201488).ir_value(),
                    (sa + 8 * half).ir_value(),
                    (sb + 8 * half).ir_value(),
                    accumulate.ir_value(),
                ],
                asm_string="{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $6, 0;\n\ttcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [$0], $1, $2, $3, [$4], [$5], p;\n}",
                constraints="r,l,l,r,r,r,r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=cutlass_llvm.AsmDialect.AD_ATT,
            )


@cute.jit
def _read_accumulator(base):
    result = cute.make_rmem_tensor((32,), cutlass.Float32)
    atom = cute.make_copy_atom(
        cute.nvgpu.tcgen05.Ld32x32bOp(cute.nvgpu.tcgen05.Repetition.x32),
        cutlass.Float32,
    )
    ptr = cute.make_ptr(
        cutlass.Float32,
        cutlass.Uint32(base),
        mem_space=cute.AddressSpace.tmem,
        assumed_align=1,
    )
    cute.copy(atom, cute.make_tensor(ptr, cute.make_layout((32,), stride=(1,))), result)
    cute.arch.fence_view_async_tmem_load()
    return result


@cute.jit
def _reduce(values, factor, buf_addr, out, pair, topk, col, tid):
    rowid = tid % 128
    panel = tid // 128
    for j in cutlass.range_constexpr(4):
        words = cute.make_rmem_tensor((4,), cutlass.Uint32)
        for q in cutlass.range_constexpr(4):
            idx = j * 8 + q * 2
            words[q] = cutlass.Uint32(
                prims.cvt_packfloat_f32(
                    values[idx + 1] * factor,
                    values[idx] * factor,
                    0,
                    prims.CVTPackFloat.BF16X2,
                    rnd=prims.FPRoundingMode.RN,
                )
            )
        vector = cutlass.Vector.from_elements(
            [words[0], words[1], words[2], words[3]], cutlass.Uint32
        )
        addr = buf_addr + cutlass.Uint32(rowid * 272 + panel * 64 + j * 16)
        prims.store_ext(
            vector.ir_value(),
            cute.make_ptr(
                cutlass.Uint32, addr, mem_space=cute.AddressSpace.smem, assumed_align=16
            ),
        )
    cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.barrier(barrier_id=15, number_of_threads=512)
    if (pair >= 0) & (panel == 0):
        prims.cp_reduce_async_bulk_global_shared_cta(
            out + (pair // topk * 1536 + col),
            cute.make_ptr(
                cutlass.Uint8,
                buf_addr + cutlass.Uint32(tid * 272),
                mem_space=cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cutlass.Int32(256),
            op=prims.CpReduceOp.ADD,
            type=prims.CpReduceType.BF16,
            noftz=True,
        )
        cute.arch.cp_async_bulk_commit_group()
        cute.arch.cp_async_bulk_wait_group(0, read=True)
    cute.arch.barrier(barrier_id=15, number_of_threads=512)


@cute.jit
def _group_columns(work, ordinal, total):
    # Keep eight successive columns on the same SM. Leave an incomplete
    # final wave in linear order so every column is produced exactly once.
    step = cute.arch.grid_dim()[0] * 8
    start = ordinal // 8 * step
    grouped = start + cute.arch.block_idx()[0] * 8 + ordinal % 8
    return cutlass.select_(start + step <= total, grouped, work)


@cute.jit
def _advance(stage, phase, depth: cutlass.Constexpr):
    wrap = stage[0] + 1 == depth
    stage[0] = cutlass.select_(wrap, cutlass.Uint32(0), stage[0] + 1)
    phase[0] = cutlass.select_(wrap, phase[0] ^ cutlass.Uint32(1), phase[0])


@cute.jit
def _load(addr, desc, coords, barrier):
    ptr = cute.make_ptr(
        cutlass.Uint8,
        cutlass.Uint32(addr),
        mem_space=cute.AddressSpace.smem,
        assumed_align=16,
    )
    prims.cp_async_bulk_tensor_shared_cta_global(
        ptr, desc.get_ptr(), coords, barrier, mode=prims.TMALoadMode.TILE
    )


# Six stages keep all 1536 input channels resident across successive FC1
# column tiles. Warp 16 loads, warp 17 computes and warp 18 clears output.
@cute.kernel
def _project(
    a: cutlass.GridConstant[TensorMap],
    b: cutlass.GridConstant[TensorMap],
    sb: cutlass.GridConstant[TensorMap],
    experts: cute.Pointer,
    active: cute.Pointer,
    alpha: cute.Pointer,
    weights: cute.Pointer,
    scale: cute.Pointer,
    limit: cute.Pointer,
    y: cutlass.GridConstant[TensorMap],
    sy: cutlass.GridConstant[TensorMap],
    out: cute.Pointer,
    tokens: cutlass.Int32,
    panels: cutlass.Int32,
):
    tid = cutlass.Int32(cute.arch.thread_idx()[0])
    warp = cutlass.Int32(cute.arch.warp_idx())
    lane = cutlass.Int32(cute.arch.lane_idx())
    bid = cutlass.Int32(cute.arch.block_idx()[0])
    grid_dim = cute.arch.grid_dim()
    smem_raw = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
    smem = smem_raw.toint()
    _flat_layout = cute.make_layout((2147483647,), stride=(1,))
    _experts = cute.make_tensor(experts, _flat_layout)
    _active = cute.make_tensor(active, _flat_layout)
    _alpha = cute.make_tensor(alpha, _flat_layout)
    _weights = cute.make_tensor(weights, _flat_layout)
    _scale = cute.make_tensor(scale, _flat_layout)
    _limit = cute.make_tensor(limit, _flat_layout)
    # The first KiB holds barriers. Each input panel is 16 KiB of data plus 2 KiB of scales.
    lhs_addr = smem + 1024
    rhs_addr = smem + 19456
    asf_addr = smem + 17408
    bsf_addr = smem + 35840
    # Three output slots follow the six input stages.
    packed_data_addr = smem + 222208
    packed_sf = cute.recast_ptr(smem_raw + 246784, dtype=cutlass.Uint8)
    packed_sf_addr = smem + 246784
    full_addr = cute.recast_ptr(smem_raw, dtype=cutlass.Uint64)
    free_addr = cute.recast_ptr(smem_raw + 48, dtype=cutlass.Uint64)
    done_addr = cute.recast_ptr(smem_raw + 96, dtype=cutlass.Uint64)
    empty_addr = cute.recast_ptr(smem_raw + 104, dtype=cutlass.Uint64)
    if warp == 0:
        with cute.arch.elect_one():
            for stage in cutlass.range_constexpr(6):
                cute.arch.mbarrier_init(full_addr + stage, 1)
                cute.arch.mbarrier_init(free_addr + stage, 1)
            cute.arch.mbarrier_init(done_addr + 0, 1)
            cute.arch.mbarrier_init(empty_addr + 0, 16)
    cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()
    _tmem_hold = cute.recast_ptr(smem_raw + 112, dtype=cutlass.Uint32)
    if warp == 0:
        cute.arch.alloc_tmem(256, _tmem_hold, is_two_cta=False, arch="sm_100")
    cute.arch.sync_threads()
    prims.tcgen05_fence("after_thread_sync")
    _tmem_base_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Float32, 4, _tmem_hold)
    taddr = _tmem_base_ptr.toint()
    tmem_acc = cutlass.Int32(taddr)
    tmem_tsa = cutlass.Int32(taddr + 128)
    tmem_tsb = cutlass.Int32(taddr + 144)
    if warp == 16:
        s = cute.make_rmem_tensor((1,), cutlass.Uint32)
        resident = cute.make_rmem_tensor((1,), cutlass.Int32)
        ordinal = cute.make_rmem_tensor((1,), cutlass.Int32)
        _phase_free = cute.make_rmem_tensor((1,), cutlass.Uint32)
        s[0] = cutlass.Uint32(0)
        resident[0] = cutlass.Int32(-1)
        ordinal[0] = cutlass.Int32(0)
        _phase_free[0] = cutlass.Uint32(1)
        for work in cutlass.range(
            cutlass.Int32(bid),
            cutlass.Int32((_active[0] * (panels * 2))),
            cutlass.Int32(grid_dim[0]),
        ):
            index = _group_columns(work, ordinal[0], _active[0] * panels * 2)
            m = index // (panels * 2)
            n = index % (panels * 2)
            ordinal[0] += cutlass.Int32(1)
            w = cutlass.Int32(((_experts[m] * (panels * 2)) + n))
            for k in cutlass.range(
                cutlass.Int32(0), cutlass.Int32(6), cutlass.Int32(1)
            ):
                cute.arch.mbarrier_wait(free_addr + s[0], _phase_free[0])
                if prims.elect_sync():
                    if resident[0] == m:
                        cute.arch.mbarrier_arrive_and_expect_tx(full_addr + s[0], 18432)
                    else:
                        cute.arch.mbarrier_arrive_and_expect_tx(full_addr + s[0], 36864)
                        _load(
                            lhs_addr + s[0] * 36864,
                            a,
                            [cutlass.Int32(0), (m * 6 + k) * 144],
                            full_addr + s[0],
                        )
                    _load(
                        rhs_addr + s[0] * 36864, b, [k * 128, w * 128], full_addr + s[0]
                    )
                    _load(
                        bsf_addr + s[0] * 36864,
                        sb,
                        [cutlass.Int32(0), (w * 6 + k) * 16],
                        full_addr + s[0],
                    )
                _advance(s, _phase_free, 6)
            resident[0] = cutlass.Int32(m)
    elif warp == 17:
        t = cute.make_rmem_tensor((1,), cutlass.Uint32)
        empty_phase = cute.make_rmem_tensor((1,), cutlass.Uint32)
        _phase_full = cute.make_rmem_tensor((1,), cutlass.Uint32)
        t[0] = cutlass.Uint32(0)
        empty_phase[0] = cutlass.Uint32(1)
        _phase_full[0] = cutlass.Uint32(0)
        for _ in cutlass.range(
            cutlass.Int32(bid),
            cutlass.Int32((_active[0] * (panels * 2))),
            cutlass.Int32(grid_dim[0]),
        ):
            cute.arch.mbarrier_wait(empty_addr, empty_phase[0])
            empty_phase[0] ^= cutlass.Uint32(1)
            for kk in cutlass.range(
                cutlass.Int32(0), cutlass.Int32(6), cutlass.Int32(1)
            ):
                cute.arch.mbarrier_wait(full_addr + t[0], _phase_full[0])
                prims.tcgen05_fence("after_thread_sync")

                offset = t[0] * 36864
                _load_scales(asf_addr + offset, tmem_tsa)
                _load_scales(bsf_addr + offset, tmem_tsb)
                _multiply(
                    lhs_addr, rhs_addr, offset >> 4, tmem_acc, tmem_tsa, tmem_tsb, kk
                )
                with cute.arch.elect_one():
                    cute.nvgpu.tcgen05.commit(
                        free_addr + t[0], None, cute.nvgpu.tcgen05.CtaGroup.ONE
                    )
                _advance(t, _phase_full, 6)
            with cute.arch.elect_one():
                cute.nvgpu.tcgen05.commit(
                    done_addr, None, cute.nvgpu.tcgen05.CtaGroup.ONE
                )
    elif warp <= 15:
        slot = cute.make_rmem_tensor((1,), cutlass.Int32)
        ordinal = cute.make_rmem_tensor((1,), cutlass.Int32)
        done_phase = cute.make_rmem_tensor((1,), cutlass.Uint32)
        L = cutlass.Float32(_limit[0])
        slot[0] = cutlass.Int32(0)
        ordinal[0] = cutlass.Int32(0)
        done_phase[0] = cutlass.Uint32(0)
        for ew in cutlass.range(
            cutlass.Int32(bid),
            cutlass.Int32((_active[0] * (panels * 2))),
            cutlass.Int32(grid_dim[0]),
        ):
            index = _group_columns(ew, ordinal[0], _active[0] * panels * 2)
            tile = index // (panels * 2)
            coltile = index % (panels * 2)
            ordinal[0] += cutlass.Int32(1)
            rowid = cutlass.Int32((tid % 128))
            panel = cutlass.Int32((tid // 128))
            r = cutlass.Int32(((tile * 128) + rowid))
            factor = cutlass.Float32(_alpha[_experts[tile]])
            g = _scale[_experts[tile]]
            base = cutlass.Int32(
                (
                    (taddr + cutlass.Uint32(((rowid // 32) << 21)))
                    + cutlass.Uint32((panel * 32))
                )
            )

            coeff = _weights[r]
            cute.arch.mbarrier_wait(done_addr, done_phase[0])
            done_phase[0] ^= cutlass.Uint32(1)
            prims.tcgen05_fence("after_thread_sync")
            values = _read_accumulator(base)
            prims.tcgen05_fence("before_thread_sync")
            if prims.elect_sync():
                cute.arch.mbarrier_arrive(empty_addr)
            payload = cute.make_rmem_tensor((4,), cutlass.Uint32)
            for sub in cutlass.range_constexpr(0, 2, 1):
                part = cutlass.Int32(((panel * 2) + sub))
                v = cute.make_rmem_tensor((16,), cutlass.Float32)
                mx = cutlass.Float32(0.0)
                for j in cutlass.range_constexpr(8):
                    i = j * 2
                    a0, a1 = _round_to_bf16x2(
                        values[sub * 16 + i] * factor, values[sub * 16 + i + 1] * factor
                    )
                    h0, h1 = _round_to_bf16x2(
                        _tanh_approx_f32(_div_full_f32(a0, L)) * L,
                        _tanh_approx_f32(_div_full_f32(a1, L)) * L,
                    )
                    p0 = cute.arch.fmax(0.0, h0, ftz=False)
                    p1 = cute.arch.fmax(0.0, h1, ftz=False)
                    a0, a1 = _round_to_bf16x2(p0 * p0, p1 * p1)
                    v0, v1 = _round_to_bf16x2(a0 * coeff, a1 * coeff)
                    v[i] = v0
                    v[i + 1] = v1
                    mx = cute.arch.fmax(
                        mx,
                        cute.arch.fmax(cute.math.abs(v0), cute.math.abs(v1), ftz=False),
                        ftz=False,
                    )
                scales = cute.make_rmem_tensor((2,), cutlass.Float8E4M3FN)
                raw = cute.make_rmem_tensor((2,), cutlass.Float32)
                raw[0] = mx * _div_full_f32(g, cutlass.Float32(6.0))
                raw[1] = raw[0]
                scales.store(raw.load().to(cutlass.Float8E4M3FN))
                block_scale = cutlass.Float32(scales.load().to(cutlass.Float32)[0])
                inv = cutlass.Float32(0.0)
                if block_scale > 0.0:
                    inv = _div_full_f32(g, block_scale)
                code = scales.load().bitcast(cutlass.Uint8)[0]
                for word in cutlass.range_constexpr(2):
                    packed = cutlass.Uint32(0)
                    for j in cutlass.range_constexpr(4):
                        index = word * 8 + j * 2
                        byte = prims.cvt_packfloat_f32(
                            v[index + 1] * inv,
                            v[index] * inv,
                            0,
                            prims.CVTPackFloat.E2M1X2,
                            rnd=prims.FPRoundingMode.RN,
                            sat=prims.SaturationModeKind.SATFINITE,
                        )
                        packed = packed | ((cutlass.Uint32(byte) & 0xFF) << (8 * j))
                    payload[sub * 2 + word] = packed
                sw = cutlass.Int32(
                    (
                        ((((part // 4) * 512) + (lane * 16)) + ((rowid // 32) * 4))
                        + (part % 4)
                    )
                )
                prims.store_ext(
                    cutlass.Uint8(code).ir_value(),
                    (packed_sf + ((slot[0] * 1024) + (sw ^ (((sw // 128) % 8) * 16)))),
                )
            byte_pos = cutlass.Int32(
                (
                    ((slot[0] * 8192) + (rowid * 64))
                    + ((panel ^ ((rowid // 2) % 4)) * 16)
                )
            )
            vector = cutlass.Vector.from_elements(
                [
                    cutlass.Uint32(payload[0]),
                    cutlass.Uint32(payload[1]),
                    cutlass.Uint32(payload[2]),
                    cutlass.Uint32(payload[3]),
                ],
                cutlass.Uint32,
            )
            prims.store_ext(
                vector.ir_value(),
                cute.make_ptr(
                    cutlass.Uint32,
                    cutlass.Uint32((packed_data_addr + cutlass.Uint32(byte_pos))),
                    mem_space=cute.AddressSpace.smem,
                    assumed_align=16,
                ),
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=15, number_of_threads=512)
            if warp == 0:
                if prims.elect_sync():
                    prims.cp_async_bulk_tensor_global_shared_cta(
                        y.get_ptr(),
                        cute.make_ptr(
                            cutlass.Uint8,
                            cutlass.Uint32(
                                (packed_data_addr + cutlass.Uint32((slot[0] * 8192)))
                            ),
                            mem_space=cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        [
                            cutlass.Int32(((coltile % 2) * 64)),
                            cutlass.Int32((((tile * panels) + (coltile // 2)) * 144)),
                        ],
                        mode=prims.TMAStoreMode.TILE,
                    )
                    prims.cp_async_bulk_tensor_global_shared_cta(
                        sy.get_ptr(),
                        cute.make_ptr(
                            cutlass.Uint8,
                            cutlass.Uint32(
                                (packed_sf_addr + cutlass.Uint32((slot[0] * 1024)))
                            ),
                            mem_space=cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        [
                            cutlass.Int32(0),
                            cutlass.Int32(
                                (
                                    ((((tile * panels) + (coltile // 2)) * 144) + 128)
                                    + ((coltile % 2) * 8)
                                )
                            ),
                        ],
                        mode=prims.TMAStoreMode.TILE,
                    )
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(1, read=True)
            slot[0] = cutlass.Int32(((slot[0] + 1) % 3))
        cute.arch.cp_async_bulk_wait_group(0, read=False)
    elif warp == 18:
        zeros = (
            cutlass.Vector.from_elements([cutlass.Float32(0.0)] * 8, cutlass.Float32)
            .to(cutlass.BFloat16)
            .bitcast(cutlass.Int16)
        )
        for index in cutlass.range(bid * 32 + lane, tokens * 192, grid_dim[0] * 32):
            prims.store_ext(
                zeros.ir_value(), cute.recast_ptr(out, dtype=cutlass.Int16) + index * 8
            )
    cute.arch.sync_threads()
    if warp == 0:
        cute.arch.dealloc_tmem(_tmem_base_ptr, 256, is_two_cta=False, arch="sm_100")
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)


# FC2 keeps two accumulators and consumes each packed panel only once.
@cute.kernel
def _finalize(
    a: cutlass.GridConstant[TensorMap],
    b: cutlass.GridConstant[TensorMap],
    sb: cutlass.GridConstant[TensorMap],
    experts: cute.Pointer,
    active: cute.Pointer,
    mapping: cute.Pointer,
    alpha: cute.Pointer,
    out: cute.Pointer,
    panels: cutlass.Int32,
    topk: cutlass.Int32,
):
    tid = cutlass.Int32(cute.arch.thread_idx()[0])
    warp = cutlass.Int32(cute.arch.warp_idx())
    bid = cutlass.Int32(cute.arch.block_idx()[0])
    grid_dim = cute.arch.grid_dim()
    smem_raw = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
    smem = smem_raw.toint()
    _flat_layout = cute.make_layout((2147483647,), stride=(1,))
    _experts = cute.make_tensor(experts, _flat_layout)
    _active = cute.make_tensor(active, _flat_layout)
    _mapping = cute.make_tensor(mapping, _flat_layout)
    _alpha = cute.make_tensor(alpha, _flat_layout)
    # Two contiguous weight panels share one load, as do their scale factors.
    rhs2_addr = smem + 39936
    bsf2_addr = smem + 21504
    # The first KiB holds barriers. Each input panel is 16 KiB of data plus 2 KiB of scales.
    lhs_addr = smem + 1024
    rhs_addr = smem + 23552
    asf_addr = smem + 17408
    bsf_addr = smem + 19456
    # Five stages precede the reduction buffer. Pad each 256-byte row by 16 bytes.
    buf_addr = smem + 277504
    full_addr = cute.recast_ptr(smem_raw, dtype=cutlass.Uint64)
    free_addr = cute.recast_ptr(smem_raw + 40, dtype=cutlass.Uint64)
    done_addr = cute.recast_ptr(smem_raw + 80, dtype=cutlass.Uint64)
    empty_addr = cute.recast_ptr(smem_raw + 88, dtype=cutlass.Uint64)
    if warp == 0:
        with cute.arch.elect_one():
            for stage in cutlass.range_constexpr(5):
                cute.arch.mbarrier_init(full_addr + stage, 1)
                cute.arch.mbarrier_init(free_addr + stage, 1)
            cute.arch.mbarrier_init(done_addr + 0, 1)
            cute.arch.mbarrier_init(empty_addr + 0, 16)
    cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()
    _tmem_hold = cute.recast_ptr(smem_raw + 96, dtype=cutlass.Uint32)
    if warp == 0:
        cute.arch.alloc_tmem(512, _tmem_hold, is_two_cta=False, arch="sm_100")
    cute.arch.sync_threads()
    prims.tcgen05_fence("after_thread_sync")
    _tmem_base_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Float32, 4, _tmem_hold)
    taddr = _tmem_base_ptr.toint()
    tmem_acc = cutlass.Int32(taddr)
    tmem_acc2 = cutlass.Int32(taddr + 128)
    tmem_tsa = cutlass.Int32(taddr + 256)
    tmem_tsb = cutlass.Int32(taddr + 272)
    tmem_tsb2 = cutlass.Int32(taddr + 288)
    if warp == 16:
        s = cute.make_rmem_tensor((1,), cutlass.Uint32)
        _phase_free = cute.make_rmem_tensor((1,), cutlass.Uint32)
        s[0] = cutlass.Uint32(0)
        _phase_free[0] = cutlass.Uint32(1)
        for work in cutlass.range(
            cutlass.Int32(bid),
            cutlass.Int32((_active[0] * 6)),
            cutlass.Int32(grid_dim[0]),
        ):
            m = cutlass.Int32((work // 6))
            n = cutlass.Int32((work % 6))
            w = cutlass.Int32((((_experts[m] * 6) + n) * 2))
            for k in cutlass.range(
                cutlass.Int32(0), cutlass.Int32(panels), cutlass.Int32(1)
            ):
                cute.arch.mbarrier_wait(free_addr + s[0], _phase_free[0])
                if prims.elect_sync():
                    cute.arch.mbarrier_arrive_and_expect_tx(full_addr + s[0], 55296)
                    _load(
                        lhs_addr + s[0] * 55296,
                        a,
                        [cutlass.Int32(0), (m * panels + k) * 144],
                        full_addr + s[0],
                    )
                    _load(
                        rhs_addr + s[0] * 55296, b, [k * 128, w * 128], full_addr + s[0]
                    )
                    _load(
                        bsf_addr + s[0] * 55296,
                        sb,
                        [cutlass.Int32(0), k * 16, w],
                        full_addr + s[0],
                    )
                _advance(s, _phase_free, 5)
    elif warp == 17:
        t = cute.make_rmem_tensor((1,), cutlass.Uint32)
        empty_phase = cute.make_rmem_tensor((1,), cutlass.Uint32)
        _phase_full = cute.make_rmem_tensor((1,), cutlass.Uint32)
        t[0] = cutlass.Uint32(0)
        empty_phase[0] = cutlass.Uint32(1)
        _phase_full[0] = cutlass.Uint32(0)
        for _ in cutlass.range(
            cutlass.Int32(bid),
            cutlass.Int32((_active[0] * 6)),
            cutlass.Int32(grid_dim[0]),
        ):
            cute.arch.mbarrier_wait(empty_addr, empty_phase[0])
            empty_phase[0] ^= cutlass.Uint32(1)
            for kk in cutlass.range(
                cutlass.Int32(0), cutlass.Int32(panels), cutlass.Int32(1)
            ):
                cute.arch.mbarrier_wait(full_addr + t[0], _phase_full[0])
                prims.tcgen05_fence("after_thread_sync")

                offset = t[0] * 55296
                _load_scales(asf_addr + offset, tmem_tsa)
                _load_scales(bsf_addr + offset, tmem_tsb)
                _multiply(
                    lhs_addr, rhs_addr, offset >> 4, tmem_acc, tmem_tsa, tmem_tsb, kk
                )

                _load_scales(bsf2_addr + offset, tmem_tsb2)
                _multiply(
                    lhs_addr, rhs2_addr, offset >> 4, tmem_acc2, tmem_tsa, tmem_tsb2, kk
                )
                with cute.arch.elect_one():
                    cute.nvgpu.tcgen05.commit(
                        free_addr + t[0], None, cute.nvgpu.tcgen05.CtaGroup.ONE
                    )
                _advance(t, _phase_full, 5)
            with cute.arch.elect_one():
                cute.nvgpu.tcgen05.commit(
                    done_addr, None, cute.nvgpu.tcgen05.CtaGroup.ONE
                )
    elif warp <= 15:
        done_phase = cute.make_rmem_tensor((1,), cutlass.Uint32)
        done_phase[0] = cutlass.Uint32(0)
        for ew in cutlass.range(
            cutlass.Int32(bid),
            cutlass.Int32((_active[0] * 6)),
            cutlass.Int32(grid_dim[0]),
        ):
            tile = cutlass.Int32((ew // 6))
            coltile = cutlass.Int32((ew % 6))
            rowid = cutlass.Int32((tid % 128))
            panel = cutlass.Int32((tid // 128))
            r = cutlass.Int32(((tile * 128) + rowid))
            factor = cutlass.Float32(_alpha[_experts[tile]])
            base = cutlass.Int32(
                (
                    (taddr + cutlass.Uint32(((rowid // 32) << 21)))
                    + cutlass.Uint32((panel * 32))
                )
            )
            cute.arch.mbarrier_wait(done_addr, done_phase[0])
            done_phase[0] ^= cutlass.Uint32(1)
            prims.tcgen05_fence("after_thread_sync")

            left = _read_accumulator(base)
            right = _read_accumulator(base + 128)
            prims.tcgen05_fence("before_thread_sync")
            if prims.elect_sync():
                cute.arch.mbarrier_arrive(empty_addr)
            pair = cutlass.Int32(_mapping[r])

            _reduce(left, factor, buf_addr, out, pair, topk, coltile * 256, tid)
            _reduce(right, factor, buf_addr, out, pair, topk, coltile * 256 + 128, tid)
    cute.arch.sync_threads()
    if warp == 0:
        cute.arch.dealloc_tmem(_tmem_base_ptr, 512, is_two_cta=False, arch="sm_100")
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)


@cute.jit
def _launch(
    x: cute.Tensor,
    sf: cute.Tensor,
    weights: cute.Tensor,
    w1: cute.Tensor,
    s1: cute.Tensor,
    alpha1: cute.Tensor,
    scale: cute.Tensor,
    w2: cute.Tensor,
    s2: cute.Tensor,
    alpha2: cute.Tensor,
    tiles: cute.Tensor,
    limits: cute.Tensor,
    mapping: cute.Tensor,
    active: cute.Tensor,
    clamp: cute.Tensor,
    out: cute.Tensor,
    routes: cute.Tensor,
    gains: cute.Tensor,
    a: cute.Tensor,
    y: cute.Tensor,
    tokens: cutlass.Int32,
    topk: cutlass.Int32,
    panels: cutlass.Int32,
    blocks: cutlass.Int32,
    experts: cutlass.Int64,
    rows: cutlass.Int64,
    stream: cuda.CUstream,
):
    _pack(x, sf, mapping, limits, active, routes, gains, weights, a, topk).launch(
        grid=(blocks * 12, 1, 1), block=(256, 1, 1), stream=stream
    )
    width = cutlass.Int64(panels) * 128
    count = experts * width * 2
    height = rows * 144 // 128
    inputs = create_tensor_map_tiled(
        a.iterator.toint(),
        cutlass.Uint8,
        [cutlass.Int64(128), cutlass.Int64(height * 6)],
        [cutlass.Int64(8)],
        [128, 144],
        swizzle=TensorMapSwizzle.s128b,
        l2_promotion=TensorMapL2Promotion.none,
        oob_fill=TensorMapFloatOOBFill.none,
    )
    first = create_tensor_map_tiled(
        w1.iterator.toint(),
        cutlass.Uint8,
        [cutlass.Int64(768), cutlass.Int64(count)],
        [cutlass.Int64(48)],
        [128, 128],
        swizzle=TensorMapSwizzle.s128b,
        l2_promotion=TensorMapL2Promotion.none,
        oob_fill=TensorMapFloatOOBFill.none,
    )
    first_sf = create_tensor_map_tiled(
        s1.iterator.toint(),
        cutlass.Uint8,
        [cutlass.Int64(128), cutlass.Int64(count * 6 // 8)],
        [cutlass.Int64(8)],
        [128, 16],
        swizzle=TensorMapSwizzle.none,
        l2_promotion=TensorMapL2Promotion.none,
        oob_fill=TensorMapFloatOOBFill.none,
    )
    values = create_tensor_map_tiled(
        y.iterator.toint(),
        cutlass.Uint8,
        [cutlass.Int64(128), cutlass.Int64(height * panels)],
        [cutlass.Int64(8)],
        [64, 128],
        swizzle=TensorMapSwizzle.s64b,
        l2_promotion=TensorMapL2Promotion.none,
        oob_fill=TensorMapFloatOOBFill.none,
    )
    scales = create_tensor_map_tiled(
        y.iterator.toint(),
        cutlass.Uint8,
        [cutlass.Int64(128), cutlass.Int64(height * panels)],
        [cutlass.Int64(8)],
        [128, 8],
        swizzle=TensorMapSwizzle.none,
        l2_promotion=TensorMapL2Promotion.none,
        oob_fill=TensorMapFloatOOBFill.none,
    )
    packed = create_tensor_map_tiled(
        y.iterator.toint(),
        cutlass.Uint8,
        [cutlass.Int64(128), cutlass.Int64(height * panels)],
        [cutlass.Int64(8)],
        [128, 144],
        swizzle=TensorMapSwizzle.s128b,
        l2_promotion=TensorMapL2Promotion.none,
        oob_fill=TensorMapFloatOOBFill.none,
    )
    second = create_tensor_map_tiled(
        w2.iterator.toint(),
        cutlass.Uint8,
        [cutlass.Int64(width), cutlass.Int64(experts * 1536)],
        [cutlass.Int64(width // 16)],
        [128, 256],
        swizzle=TensorMapSwizzle.s128b,
        l2_promotion=TensorMapL2Promotion.none,
        oob_fill=TensorMapFloatOOBFill.none,
    )
    second_sf = create_tensor_map_tiled(
        s2.iterator.toint(),
        cutlass.Uint8,
        [cutlass.Int64(128), cutlass.Int64(panels * 16), cutlass.Int64(experts * 12)],
        [cutlass.Int64(8), cutlass.Int64(panels * 128)],
        [128, 16, 2],
        swizzle=TensorMapSwizzle.none,
        l2_promotion=TensorMapL2Promotion.none,
        oob_fill=TensorMapFloatOOBFill.none,
    )

    _project(
        inputs,
        first,
        first_sf,
        tiles.iterator,
        active.iterator,
        alpha1.iterator,
        gains.iterator,
        scale.iterator,
        clamp.iterator,
        values,
        scales,
        out.iterator,
        tokens,
        panels,
    ).launch(
        grid=(blocks, 1, 1),
        block=(608, 1, 1),
        smem=249856,
        min_blocks_per_mp=1,
        stream=stream,
    )
    _finalize(
        packed,
        second,
        second_sf,
        tiles.iterator,
        active.iterator,
        routes.iterator,
        alpha2.iterator,
        out.iterator,
        panels,
        topk,
    ).launch(
        grid=(blocks, 1, 1),
        block=(576, 1, 1),
        smem=312320,
        min_blocks_per_mp=1,
        stream=stream,
    )


@cache
def _compile():
    u, i, f = cutlass.Uint8, cutlass.Int32, cutlass.Float32
    types = (i, i, f, u, u, f, f, u, u, f, i, i, i, i, f, cutlass.BFloat16, i, f, i, u)
    args = [
        make_fake_tensor(
            dtype, (cute.sym_int64(symbol=f"size{j}"),), (1,), assumed_align=16
        )
        for j, dtype in enumerate(types)
    ]
    return cute.compile(
        _launch,
        *args,
        i(1),
        i(1),
        i(1),
        i(1),
        cutlass.Int64(1),
        cutlass.Int64(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --ptxas-options=--opt-level=2 --gpu-arch=sm_107a",
    )


def run(
    x,
    sf,
    weights,
    w1,
    s1,
    alpha1,
    scale,
    w2,
    s2,
    alpha2,
    tiles,
    limits,
    mapping,
    active,
    clamp,
    out,
):
    rows = mapping.numel()
    panels = w1.shape[1] // 256
    blocks = torch.cuda.get_device_properties(x.device).multi_processor_count
    routes = torch.empty_like(mapping)
    gains = torch.empty(rows, dtype=torch.float32, device=x.device)
    a = torch.empty(rows * 216, device=x.device, dtype=torch.int32)
    y = torch.empty(rows * panels * 144, device=x.device, dtype=torch.uint8)

    def raw(t):
        return t.view(torch.uint8).as_strided((t.numel(),), (1,))

    i = cutlass.Int32
    launch = _compile()
    with tvm_ffi.use_torch_stream():
        launch(
            x.view(torch.int32).view(-1),
            sf.view(torch.uint8).view(-1).view(torch.int32),
            weights.view(-1),
            w1.view(-1),
            raw(s1),
            alpha1.view(-1),
            scale.view(-1).expand(w1.size(0)).contiguous(),
            w2.view(-1),
            raw(s2),
            alpha2.view(-1),
            tiles.view(-1),
            limits.view(-1),
            mapping.view(-1),
            active.view(-1),
            clamp.view(-1),
            out.view(-1),
            routes.view(-1),
            gains,
            a,
            y,
            i(x.shape[0]),
            i(weights.shape[1]),
            i(panels),
            i(blocks),
            cutlass.Int64(w1.shape[0]),
            cutlass.Int64(rows),
        )
    return out
