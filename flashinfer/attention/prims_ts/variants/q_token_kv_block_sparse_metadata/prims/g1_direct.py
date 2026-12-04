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

"""Ultra-low-latency prims 1-warp-per-head direct-Q1 NVFP4 kernel.

Zero TMEM, zero TMA, zero SMEM merge, zero CTA barriers on non-split P=0:
  - Block size = heads_q_per_kv * 32 (512 threads = 16 warps for Hq/Hkv=16,
    256 threads = 8 warps for Hq/Hkv=8): each warp owns exactly 1 Q head!
  - All warps walk the same 4-token KV blocks in lockstep (100% L1 broadcast),
    issuing all 4 tokens' K+V loads back-to-back per block for 4x L2 MLP.
  - Only ~40 registers/thread (zero spills), native SM103 E2M1/E4M3 PTX
    dequant, FP32 dot + lazy online softmax (1 rebase check per 4-token block).
  - For split-KV, all warps participate in 1-pass coalesced L2 reduction.
"""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_drv
from cutlass import Float32, Int32, Int64, Uint8
from cutlass.experimental import primitives as prims


_LAZY_REBASE_LOG2 = 16.0
_NEG_INF_F32 = -3.4028234663852886e38


@cute.jit
def _ld_global_nc_u32(addr64: Int64) -> Int32:
    return cute.arch.inline_ptx(
        "ld.global.nc.u32 {$w0}, [{$r0}];",
        write_only_types=[Int32],
        read_only_args=[addr64],
    )


@cute.jit
def _ld_global_nc_u8(addr64: Int64) -> Int32:
    return cute.arch.inline_ptx(
        "ld.global.nc.u8 {$w0}, [{$r0}];",
        write_only_types=[Int32],
        read_only_args=[addr64],
    )


@cute.jit
def _ld_global_nc_v4_b32(addr64: Int64):
    return cute.arch.inline_ptx(
        "ld.global.nc.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[addr64],
    )


@cute.jit
def _ld_global_v4_b32(addr64: Int64):
    return cute.arch.inline_ptx(
        "ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[addr64],
    )


@cute.jit
def _st_global_v4_b32_cs(
    addr64: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32
) -> None:
    cute.arch.inline_ptx(
        "st.global.L1::no_allocate.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr64, w0, w1, w2, w3],
    )


@cute.jit
def _fence_and_atomic_add_s32(addr64: Int64) -> Int32:
    return cute.arch.inline_ptx(
        "fence.acq_rel.gpu;\natom.acq_rel.gpu.global.add.s32 {$w0}, [{$r0}], 1;",
        write_only_types=[Int32],
        read_only_args=[addr64],
    )


@cute.jit
def _st_global_relaxed_s32(addr64: Int64, val: Int32) -> None:
    cute.arch.inline_ptx(
        "st.relaxed.gpu.global.s32 [{$r0}], {$r1};",
        read_only_args=[addr64, val],
    )


@cute.jit
def _dequant_dot8_nvfp4(
    q0: Int32,
    q1: Int32,
    q2: Int32,
    q3: Int32,
    k_u32: Int32,
    k_sf_u8: Int32,
) -> Float32:
    """Dequantize 8 NVFP4 K values and dot with 8 BF16 Q values using native fma.rn.bf16x2."""
    return cute.arch.inline_ptx(
        """{
            .reg .b8 b0, b1, b2, b3;
            .reg .b16 s16;
            .reg .b32 z, sbf, sf2, p0, p1, p2, p3, acc0, acc1, t0, t1;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 z, 0;
            cvt.u16.u32 s16, {$r5};
            cvt.rn.bf16x2.e4m3x2 sbf, s16;
            prmt.b32 sf2, sbf, sbf, 0x1010;
            mov.b32 {b0, b1, b2, b3}, {$r4};
            cvt.rn.bf16x2.e2m1x2 p0, b0;
            cvt.rn.bf16x2.e2m1x2 p1, b1;
            cvt.rn.bf16x2.e2m1x2 p2, b2;
            cvt.rn.bf16x2.e2m1x2 p3, b3;
            mul.rn.bf16x2 p0, p0, sf2;
            mul.rn.bf16x2 p1, p1, sf2;
            mul.rn.bf16x2 p2, p2, sf2;
            mul.rn.bf16x2 p3, p3, sf2;
            mul.rn.bf16x2 acc0, {$r0}, p0;
            mul.rn.bf16x2 acc1, {$r1}, p1;
            fma.rn.bf16x2 acc0, {$r2}, p2, acc0;
            fma.rn.bf16x2 acc1, {$r3}, p3, acc1;
            prmt.b32 t0, acc0, z, 0x1044; mov.b32 f0, t0;
            prmt.b32 t1, acc0, z, 0x3244; mov.b32 f1, t1;
            prmt.b32 t0, acc1, z, 0x1044; mov.b32 f2, t0;
            prmt.b32 t1, acc1, z, 0x3244; mov.b32 f3, t1;
            add.f32 f0, f0, f1;
            add.f32 f2, f2, f3;
            add.f32 {$w0}, f0, f2;
        }""",
        write_only_types=[Float32],
        read_only_args=[q0, q1, q2, q3, k_u32, k_sf_u8],
    )


@cute.jit
def _dequant_fma8_nvfp4_v(
    v_u32: Int32,
    v_sf_u8: Int32,
    pw: Float32,
    o0: Float32,
    o1: Float32,
    o2: Float32,
    o3: Float32,
    o4: Float32,
    o5: Float32,
    o6: Float32,
    o7: Float32,
):
    """Dequantize 8 NVFP4 V values and accumulate pw * V into FP32 o0..o7 in 1 PTX region."""
    return cute.arch.inline_ptx(
        """{
            .reg .b8 b0, b1, b2, b3;
            .reg .b16 s16;
            .reg .b32 z, sbf, sf2, p0, p1, p2, p3, t;
            .reg .f32 f;
            mov.b32 z, 0;
            cvt.u16.u32 s16, {$r1};
            cvt.rn.bf16x2.e4m3x2 sbf, s16;
            prmt.b32 sf2, sbf, sbf, 0x1010;
            mov.b32 {b0, b1, b2, b3}, {$r0};
            cvt.rn.bf16x2.e2m1x2 p0, b0;
            cvt.rn.bf16x2.e2m1x2 p1, b1;
            cvt.rn.bf16x2.e2m1x2 p2, b2;
            cvt.rn.bf16x2.e2m1x2 p3, b3;
            mul.rn.bf16x2 p0, p0, sf2;
            mul.rn.bf16x2 p1, p1, sf2;
            mul.rn.bf16x2 p2, p2, sf2;
            mul.rn.bf16x2 p3, p3, sf2;
            prmt.b32 t, p0, z, 0x1044; mov.b32 f, t; fma.rn.f32 {$w0}, f, {$r2}, {$r3};
            prmt.b32 t, p0, z, 0x3244; mov.b32 f, t; fma.rn.f32 {$w1}, f, {$r2}, {$r4};
            prmt.b32 t, p1, z, 0x1044; mov.b32 f, t; fma.rn.f32 {$w2}, f, {$r2}, {$r5};
            prmt.b32 t, p1, z, 0x3244; mov.b32 f, t; fma.rn.f32 {$w3}, f, {$r2}, {$r6};
            prmt.b32 t, p2, z, 0x1044; mov.b32 f, t; fma.rn.f32 {$w4}, f, {$r2}, {$r7};
            prmt.b32 t, p2, z, 0x3244; mov.b32 f, t; fma.rn.f32 {$w5}, f, {$r2}, {$r8};
            prmt.b32 t, p3, z, 0x1044; mov.b32 f, t; fma.rn.f32 {$w6}, f, {$r2}, {$r9};
            prmt.b32 t, p3, z, 0x3244; mov.b32 f, t; fma.rn.f32 {$w7}, f, {$r2}, {$r10};
        }""",
        write_only_types=[
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
        ],
        read_only_args=[v_u32, v_sf_u8, pw, o0, o1, o2, o3, o4, o5, o6, o7],
    )


@cute.jit
def _warp_sum_f32(val: Float32) -> Float32:
    v = val
    for off in cutlass.range_constexpr(5):
        peer = Float32(
            prims.shfl_sync(
                thread_mask=0xFFFFFFFF,
                val=v,
                offset=(16 >> off),
                mask_and_clamp=0x1F,
                kind=prims.Shfl.BFLY,
            )
        )
        v = v + peer
    return v


@cute.jit
def _bf16x2_fma8_accum(
    p0: Int32,
    p1: Int32,
    p2: Int32,
    p3: Int32,
    w: Float32,
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    a4: Float32,
    a5: Float32,
    a6: Float32,
    a7: Float32,
):
    return cute.arch.inline_ptx(
        """{
            .reg .b32 z, lo, hi;
            .reg .f32 f0, f1;
            mov.b32 z, 0;
            prmt.b32 lo, {$r0}, z, 0x1044; mov.b32 f0, lo; fma.rn.f32 {$w0}, f0, {$r4}, {$r5};
            prmt.b32 hi, {$r0}, z, 0x3244; mov.b32 f1, hi; fma.rn.f32 {$w1}, f1, {$r4}, {$r6};
            prmt.b32 lo, {$r1}, z, 0x1044; mov.b32 f0, lo; fma.rn.f32 {$w2}, f0, {$r4}, {$r7};
            prmt.b32 hi, {$r1}, z, 0x3244; mov.b32 f1, hi; fma.rn.f32 {$w3}, f1, {$r4}, {$r8};
            prmt.b32 lo, {$r2}, z, 0x1044; mov.b32 f0, lo; fma.rn.f32 {$w4}, f0, {$r4}, {$r9};
            prmt.b32 hi, {$r2}, z, 0x3244; mov.b32 f1, hi; fma.rn.f32 {$w5}, f1, {$r4}, {$r10};
            prmt.b32 lo, {$r3}, z, 0x1044; mov.b32 f0, lo; fma.rn.f32 {$w6}, f0, {$r4}, {$r11};
            prmt.b32 hi, {$r3}, z, 0x3244; mov.b32 f1, hi; fma.rn.f32 {$w7}, f1, {$r4}, {$r12};
        }""",
        write_only_types=[
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
        ],
        read_only_args=[p0, p1, p2, p3, w, a0, a1, a2, a3, a4, a5, a6, a7],
    )


@cute.jit
def _scale_pack8_f32_to_bf16x2(
    o0: Float32,
    o1: Float32,
    o2: Float32,
    o3: Float32,
    o4: Float32,
    o5: Float32,
    o6: Float32,
    o7: Float32,
    sc: Float32,
):
    return cute.arch.inline_ptx(
        """{
            .reg .b64 sc2, v0, v1, v2, v3;
            .reg .f32 a, b;
            mov.b64 sc2, {{$r8}, {$r8}};
            mov.b64 v0, {{$r0}, {$r1}}; mul.rn.f32x2 v0, v0, sc2; mov.b64 {a, b}, v0; cvt.rn.bf16x2.f32 {$w0}, b, a;
            mov.b64 v1, {{$r2}, {$r3}}; mul.rn.f32x2 v1, v1, sc2; mov.b64 {a, b}, v1; cvt.rn.bf16x2.f32 {$w1}, b, a;
            mov.b64 v2, {{$r4}, {$r5}}; mul.rn.f32x2 v2, v2, sc2; mov.b64 {a, b}, v2; cvt.rn.bf16x2.f32 {$w2}, b, a;
            mov.b64 v3, {{$r6}, {$r7}}; mul.rn.f32x2 v3, v3, sc2; mov.b64 {a, b}, v3; cvt.rn.bf16x2.f32 {$w3}, b, a;
        }""",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[o0, o1, o2, o3, o4, o5, o6, o7, sc],
    )


@cute.jit
def _fused_split_kv_reduce_1pass(
    warp_idx: Int32,
    lane: Int32,
    cur_route: Int32,
    cur_hk: Int32,
    cur_q_off: Int32,
    active_splits: Int32,
    runtime_q_cap_rows: Int32,
    o_ptr: cute.Pointer,
    partial_o_ptr: cute.Pointer,
    partial_stats_ptr: cute.Pointer,
    *,
    heads_q_per_kv: cutlass.Constexpr[int],
    num_kv_heads: cutlass.Constexpr[int],
    splits_kv: cutlass.Constexpr[int],
) -> None:
    """1-pass warp-parallel L2 split-KV reduction (1 warp per Q head!)."""
    logical_kv_idx = Int64(cur_route) * Int64(num_kv_heads) + Int64(cur_hk)
    slot_base = logical_kv_idx * Int64(splits_kv)
    split_row_stride = Int64(runtime_q_cap_rows)
    split_byte_stride = split_row_stride * Int64(512)
    col_byte_off = Int64(lane * 16)
    r_idx = warp_idx

    lse_lane = Float32(-Float32.inf)
    if lane < active_splits:
        p_row_l = (slot_base + Int64(lane)) * split_row_stride + Int64(r_idx)
        lse_p = cutlass.inttoptr(
            partial_stats_ptr.toint() + p_row_l * Int64(4),
            mem_space=1,
            dtype=Float32,
        )
        lse_lane = lse_p.load(alignment=4)

    m_max = lse_lane
    for bi in cutlass.range_constexpr(5):
        if cutlass.const_expr((16 >> bi) < splits_kv):
            peer = Float32(
                prims.shfl_sync(
                    thread_mask=0xFFFFFFFF,
                    val=m_max,
                    offset=(16 >> bi),
                    mask_and_clamp=0x1F,
                    kind=prims.Shfl.BFLY,
                )
            )
            m_max = cute.math.max(m_max, peer, ftz=True)

    w_lane = Float32(0.0)
    if (lane < active_splits) & (lse_lane > Float32(-1.0e30)):
        w_lane = cute.math.exp2(lse_lane - m_max, fastmath=True)

    w_sum = w_lane
    for bi in cutlass.range_constexpr(5):
        if cutlass.const_expr((16 >> bi) < splits_kv):
            peer_w = Float32(
                prims.shfl_sync(
                    thread_mask=0xFFFFFFFF,
                    val=w_sum,
                    offset=(16 >> bi),
                    mask_and_clamp=0x1F,
                    kind=prims.Shfl.BFLY,
                )
            )
            w_sum = w_sum + peer_w

    inv_sum = cute.math.rcp(
        cute.math.max(w_sum, Float32(1.0e-12), ftz=True), approx=True
    )
    norm_w_lane = w_lane * inv_sum

    a0 = Float32(0.0)
    a1 = Float32(0.0)
    a2 = Float32(0.0)
    a3 = Float32(0.0)
    a4 = Float32(0.0)
    a5 = Float32(0.0)
    a6 = Float32(0.0)
    a7 = Float32(0.0)

    slot0_addr64 = (
        partial_o_ptr.toint()
        + Int64(r_idx) * Int64(512)
        + col_byte_off
        + slot_base * split_byte_stride
    )

    n_full4 = active_splits >> Int32(2)
    for g4 in cutlass.range(n_full4, unroll=1):
        sp0 = g4 << Int32(2)
        w0 = Float32(
            prims.shfl_sync(
                0xFFFFFFFF, norm_w_lane, sp0 + Int32(0), 0x1F, prims.Shfl.IDX
            )
        )
        w1 = Float32(
            prims.shfl_sync(
                0xFFFFFFFF, norm_w_lane, sp0 + Int32(1), 0x1F, prims.Shfl.IDX
            )
        )
        w2 = Float32(
            prims.shfl_sync(
                0xFFFFFFFF, norm_w_lane, sp0 + Int32(2), 0x1F, prims.Shfl.IDX
            )
        )
        w3 = Float32(
            prims.shfl_sync(
                0xFFFFFFFF, norm_w_lane, sp0 + Int32(3), 0x1F, prims.Shfl.IDX
            )
        )
        b0 = slot0_addr64 + Int64(sp0) * split_byte_stride
        q00, q01, q02, q03 = _ld_global_v4_b32(b0)
        q10, q11, q12, q13 = _ld_global_v4_b32(b0 + split_byte_stride)
        q20, q21, q22, q23 = _ld_global_v4_b32(b0 + split_byte_stride * Int64(2))
        q30, q31, q32, q33 = _ld_global_v4_b32(b0 + split_byte_stride * Int64(3))
        a0, a1, a2, a3, a4, a5, a6, a7 = _bf16x2_fma8_accum(
            q00, q01, q02, q03, w0, a0, a1, a2, a3, a4, a5, a6, a7
        )
        a0, a1, a2, a3, a4, a5, a6, a7 = _bf16x2_fma8_accum(
            q10, q11, q12, q13, w1, a0, a1, a2, a3, a4, a5, a6, a7
        )
        a0, a1, a2, a3, a4, a5, a6, a7 = _bf16x2_fma8_accum(
            q20, q21, q22, q23, w2, a0, a1, a2, a3, a4, a5, a6, a7
        )
        a0, a1, a2, a3, a4, a5, a6, a7 = _bf16x2_fma8_accum(
            q30, q31, q32, q33, w3, a0, a1, a2, a3, a4, a5, a6, a7
        )

    rem_start = n_full4 << Int32(2)
    rem = active_splits - rem_start
    if rem == Int32(1):
        w0 = Float32(
            prims.shfl_sync(0xFFFFFFFF, norm_w_lane, rem_start, 0x1F, prims.Shfl.IDX)
        )
        q00, q01, q02, q03 = _ld_global_v4_b32(
            slot0_addr64 + Int64(rem_start) * split_byte_stride
        )
        a0, a1, a2, a3, a4, a5, a6, a7 = _bf16x2_fma8_accum(
            q00, q01, q02, q03, w0, a0, a1, a2, a3, a4, a5, a6, a7
        )
    elif rem == Int32(2):
        w0 = Float32(
            prims.shfl_sync(0xFFFFFFFF, norm_w_lane, rem_start, 0x1F, prims.Shfl.IDX)
        )
        w1 = Float32(
            prims.shfl_sync(
                0xFFFFFFFF, norm_w_lane, rem_start + Int32(1), 0x1F, prims.Shfl.IDX
            )
        )
        b0 = slot0_addr64 + Int64(rem_start) * split_byte_stride
        q00, q01, q02, q03 = _ld_global_v4_b32(b0)
        q10, q11, q12, q13 = _ld_global_v4_b32(b0 + split_byte_stride)
        a0, a1, a2, a3, a4, a5, a6, a7 = _bf16x2_fma8_accum(
            q00, q01, q02, q03, w0, a0, a1, a2, a3, a4, a5, a6, a7
        )
        a0, a1, a2, a3, a4, a5, a6, a7 = _bf16x2_fma8_accum(
            q10, q11, q12, q13, w1, a0, a1, a2, a3, a4, a5, a6, a7
        )
    elif rem == Int32(3):
        w0 = Float32(
            prims.shfl_sync(0xFFFFFFFF, norm_w_lane, rem_start, 0x1F, prims.Shfl.IDX)
        )
        w1 = Float32(
            prims.shfl_sync(
                0xFFFFFFFF, norm_w_lane, rem_start + Int32(1), 0x1F, prims.Shfl.IDX
            )
        )
        w2 = Float32(
            prims.shfl_sync(
                0xFFFFFFFF, norm_w_lane, rem_start + Int32(2), 0x1F, prims.Shfl.IDX
            )
        )
        b0 = slot0_addr64 + Int64(rem_start) * split_byte_stride
        q00, q01, q02, q03 = _ld_global_v4_b32(b0)
        q10, q11, q12, q13 = _ld_global_v4_b32(b0 + split_byte_stride)
        q20, q21, q22, q23 = _ld_global_v4_b32(b0 + split_byte_stride * Int64(2))
        a0, a1, a2, a3, a4, a5, a6, a7 = _bf16x2_fma8_accum(
            q00, q01, q02, q03, w0, a0, a1, a2, a3, a4, a5, a6, a7
        )
        a0, a1, a2, a3, a4, a5, a6, a7 = _bf16x2_fma8_accum(
            q10, q11, q12, q13, w1, a0, a1, a2, a3, a4, a5, a6, a7
        )
        a0, a1, a2, a3, a4, a5, a6, a7 = _bf16x2_fma8_accum(
            q20, q21, q22, q23, w2, a0, a1, a2, a3, a4, a5, a6, a7
        )

    o0, o1, o2, o3 = _scale_pack8_f32_to_bf16x2(
        a0, a1, a2, a3, a4, a5, a6, a7, Float32(1.0)
    )
    phys_row = (
        cur_q_off * Int32(num_kv_heads * heads_q_per_kv)
        + cur_hk * Int32(heads_q_per_kv)
        + r_idx
    )
    dst64 = o_ptr.toint() + Int64(phys_row) * Int64(512) + col_byte_off
    _st_global_v4_b32_cs(dst64, o0, o1, o2, o3)


@cute.kernel
def qsa_nvfp4_g1_fast_kernel(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    k_sf_ptr: cute.Pointer,
    v_sf_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    partial_o_ptr: cute.Pointer,
    partial_stats_ptr: cute.Pointer,
    split_kv_counter_ptr: cute.Pointer,
    g_cu_seqlens_q: cute.Pointer,
    g_q1_block_ids: cute.Pointer,
    q1_block_ids_stride: Int64,
    q1_block_topk: Int32,
    g_q1_block_table: cute.Pointer,
    q1_block_table_stride: Int64,
    q1_block_table_width: Int32,
    g_q1_t2r: cute.Pointer,
    g_q1_pos: cute.Pointer,
    q1_model_len: Int32,
    softmax_scale_log2: Float32,
    output_scale: Float32,
    runtime_q_cap_rows: Int32,
    heads_q_per_kv: cutlass.Constexpr[int],
    num_kv_heads: cutlass.Constexpr[int],
    interleaved_kv: cutlass.Constexpr[bool],
    use_split_kv: cutlass.Constexpr[bool],
    splits_kv: cutlass.Constexpr[int],
    storage_page_size: cutlass.Constexpr[int] = 128,
    is_nhd_kv: cutlass.Constexpr[bool] = False,
    is_fixed_q1: cutlass.Constexpr[bool] = False,
) -> None:
    """1-warp-per-head zero-TMEM zero-SMEM direct-Q1 NVFP4 kernel."""
    smem_flag = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)

    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = cute.arch.lane_idx()
    bid_x, bid_y, bid_z = cute.arch.block_idx()

    split_idx = Int32(bid_x) if use_split_kv else Int32(0)
    cur_hk = Int32(bid_y)
    cur_route = Int32(bid_z)

    q_row = cur_route if is_fixed_q1 else Int32(g_cu_seqlens_q[cur_route])
    q_req = Int32(g_q1_t2r[q_row])
    q_pos = Int32(g_q1_pos[q_row])
    visible = Int32(0)
    if (q_req >= Int32(0)) & (q_pos >= Int32(0)) & (q_pos < q1_model_len):
        visible = q_pos + Int32(1)
    complete = cute.math.min(visible >> Int32(2), q1_block_topk)
    tail = visible & Int32(3)
    total_blks = complete + cutlass.select_(tail > Int32(0), Int32(1), Int32(0))

    if cutlass.const_expr(use_split_kv):
        blks_per_split = cute.math.max(
            (total_blks + Int32(splits_kv - 1)) // Int32(splits_kv),
            Int32(1),
        )
        blk_begin = split_idx * blks_per_split
        blk_end = cute.math.min(blk_begin + blks_per_split, total_blks)
        active_splits = cute.math.min(
            Int32(splits_kv),
            (total_blks + blks_per_split - Int32(1)) // blks_per_split,
        )
    else:
        blk_begin = Int32(0)
        blk_end = total_blks
        active_splits = Int32(1)

    do_work = cutlass.Boolean(True)
    if cutlass.const_expr(use_split_kv):
        do_work = (blk_begin < blk_end) | (total_blks == Int32(0))

    if do_work:
        # 1 warp = 1 Q head! Load 8 BF16 dims (4 BF16x2 Int32s) into registers!
        head_id = cur_hk * Int32(heads_q_per_kv) + warp_idx
        phys_row = q_row * Int32(num_kv_heads * heads_q_per_kv) + head_id
        q0, q1, q2, q3 = _ld_global_nc_v4_b32(
            q_ptr.toint() + Int64(phys_row) * Int64(512) + Int64(lane * 16)
        )

        m_val = Float32(_NEG_INF_F32)
        l_val = Float32(0.0)
        o0 = Float32(0.0)
        o1 = Float32(0.0)
        o2 = Float32(0.0)
        o3 = Float32(0.0)
        o4 = Float32(0.0)
        o5 = Float32(0.0)
        o6 = Float32(0.0)
        o7 = Float32(0.0)

        k_base64 = k_ptr.toint()
        v_base64 = v_ptr.toint()
        ksf_base64 = k_sf_ptr.toint()
        vsf_base64 = v_sf_ptr.toint()
        lane_p_off = Int64(lane * 4)
        lane_sf_off = Int64(lane >> Int32(1))
        row_bytes = Int64(144) if interleaved_kv else Int64(128)
        page_head_stride = Int64(storage_page_size) * row_bytes
        sf_page_head_stride = Int64(storage_page_size * 16)

        phys0 = Int32(-1)
        if (q_req >= Int32(0)) & (q1_block_table_width > Int32(0)):
            phys0 = Int32(g_q1_block_table[Int64(q_req) * q1_block_table_stride])

        for blk in cutlass.range(blk_begin, blk_end, unroll=1):
            logical = Int32(-1)
            is_full4 = cutlass.Boolean(True)
            if blk < complete:
                cand = Int32(
                    g_q1_block_ids[Int64(q_row) * q1_block_ids_stride + Int64(blk)]
                )
                if (cand >= Int32(0)) & (cand < (visible >> Int32(2))):
                    logical = cand
            elif tail > Int32(0):
                logical = visible >> Int32(2)
                is_full4 = cutlass.Boolean(False)

            if logical >= Int32(0):
                if cutlass.const_expr(
                    ((storage_page_size // 4) & ((storage_page_size // 4) - 1)) == 0
                ):
                    sp = logical >> Int32(((storage_page_size // 4).bit_length() - 1))
                    sub = logical & Int32(((storage_page_size // 4) - 1))
                else:
                    sp = logical // Int32(storage_page_size // 4)
                    sub = logical - sp * Int32(storage_page_size // 4)
                if sp < q1_block_table_width:
                    phys = phys0
                    if sp != Int32(0):
                        phys = Int32(
                            g_q1_block_table[
                                Int64(q_req) * q1_block_table_stride + Int64(sp)
                            ]
                        )
                    if phys >= Int32(0):
                        tok0 = sub << Int32(2)
                        tok_stride = (
                            (Int64(num_kv_heads) * row_bytes)
                            if is_nhd_kv
                            else row_bytes
                        )
                        sf_tok_stride = (
                            Int64(num_kv_heads * 16) if is_nhd_kv else Int64(16)
                        )
                        if cutlass.const_expr(is_nhd_kv):
                            k_head_off = (
                                Int64(
                                    phys
                                    * Int32(storage_page_size)
                                    * Int32(num_kv_heads)
                                    + cur_hk
                                )
                                * row_bytes
                            )
                            sf_head_off = Int64(
                                phys * Int32(storage_page_size) * Int32(num_kv_heads)
                                + cur_hk
                            ) * Int64(16)
                        else:
                            page_head_idx = Int64(phys * Int32(num_kv_heads) + cur_hk)
                            k_head_off = page_head_idx * page_head_stride
                            sf_head_off = page_head_idx * sf_page_head_stride
                        k_b0 = (
                            k_base64
                            + k_head_off
                            + Int64(tok0) * tok_stride
                            + lane_p_off
                        )
                        v_b0 = (
                            v_base64
                            + k_head_off
                            + Int64(tok0) * tok_stride
                            + lane_p_off
                        )

                        if is_full4:
                            # Issue ALL 4 tokens' K+V loads back-to-back (4x L2 MLP + L1 broadcast!)
                            ku0 = _ld_global_nc_u32(k_b0)
                            ku1 = _ld_global_nc_u32(k_b0 + tok_stride)
                            ku2 = _ld_global_nc_u32(k_b0 + tok_stride * Int64(2))
                            ku3 = _ld_global_nc_u32(k_b0 + tok_stride * Int64(3))
                            vu0 = _ld_global_nc_u32(v_b0)
                            vu1 = _ld_global_nc_u32(v_b0 + tok_stride)
                            vu2 = _ld_global_nc_u32(v_b0 + tok_stride * Int64(2))
                            vu3 = _ld_global_nc_u32(v_b0 + tok_stride * Int64(3))
                            if cutlass.const_expr(interleaved_kv):
                                ks_b0 = (
                                    k_base64
                                    + k_head_off
                                    + Int64(tok0) * tok_stride
                                    + Int64(128)
                                    + lane_sf_off
                                )
                                vs_b0 = (
                                    v_base64
                                    + k_head_off
                                    + Int64(tok0) * tok_stride
                                    + Int64(128)
                                    + lane_sf_off
                                )
                                ks0 = _ld_global_nc_u8(ks_b0)
                                ks1 = _ld_global_nc_u8(ks_b0 + tok_stride)
                                ks2 = _ld_global_nc_u8(ks_b0 + tok_stride * Int64(2))
                                ks3 = _ld_global_nc_u8(ks_b0 + tok_stride * Int64(3))
                                vs0 = _ld_global_nc_u8(vs_b0)
                                vs1 = _ld_global_nc_u8(vs_b0 + tok_stride)
                                vs2 = _ld_global_nc_u8(vs_b0 + tok_stride * Int64(2))
                                vs3 = _ld_global_nc_u8(vs_b0 + tok_stride * Int64(3))
                            else:
                                ks_b0 = (
                                    ksf_base64
                                    + sf_head_off
                                    + Int64(tok0) * sf_tok_stride
                                    + lane_sf_off
                                )
                                ks0 = _ld_global_nc_u8(ks_b0)
                                ks1 = _ld_global_nc_u8(ks_b0 + sf_tok_stride)
                                ks2 = _ld_global_nc_u8(ks_b0 + sf_tok_stride * Int64(2))
                                ks3 = _ld_global_nc_u8(ks_b0 + sf_tok_stride * Int64(3))
                                # TRT-LLM 4-token interleaved V_sf: row (tok0 + lane_sf_off//4), col (lane_sf_off%4)*4
                                vs_row_off = Int64(
                                    tok0 + Int32(lane_sf_off >> Int64(2))
                                ) * sf_tok_stride + (
                                    (lane_sf_off & Int64(3)) << Int64(2)
                                )
                                vs_w = _ld_global_nc_u32(
                                    vsf_base64 + sf_head_off + vs_row_off
                                )
                                vs0 = vs_w & Int32(0xFF)
                                vs1 = (vs_w >> Int32(8)) & Int32(0xFF)
                                vs2 = (vs_w >> Int32(16)) & Int32(0xFF)
                                vs3 = (vs_w >> Int32(24)) & Int32(0xFF)

                            s0 = (
                                _warp_sum_f32(
                                    _dequant_dot8_nvfp4(q0, q1, q2, q3, ku0, ks0)
                                )
                                * softmax_scale_log2
                            )
                            s1 = (
                                _warp_sum_f32(
                                    _dequant_dot8_nvfp4(q0, q1, q2, q3, ku1, ks1)
                                )
                                * softmax_scale_log2
                            )
                            s2 = (
                                _warp_sum_f32(
                                    _dequant_dot8_nvfp4(q0, q1, q2, q3, ku2, ks2)
                                )
                                * softmax_scale_log2
                            )
                            s3 = (
                                _warp_sum_f32(
                                    _dequant_dot8_nvfp4(q0, q1, q2, q3, ku3, ks3)
                                )
                                * softmax_scale_log2
                            )

                            bmax = cute.math.max(
                                cute.math.max(s0, s1, ftz=True),
                                cute.math.max(s2, s3, ftz=True),
                                ftz=True,
                            )
                            if m_val < Float32(-1.0e30):
                                m_val = bmax
                            elif bmax > m_val + Float32(_LAZY_REBASE_LOG2):
                                alpha = cute.math.exp2(m_val - bmax, fastmath=True)
                                m_val = bmax
                                l_val = l_val * alpha
                                o0 = o0 * alpha
                                o1 = o1 * alpha
                                o2 = o2 * alpha
                                o3 = o3 * alpha
                                o4 = o4 * alpha
                                o5 = o5 * alpha
                                o6 = o6 * alpha
                                o7 = o7 * alpha

                            p0 = cute.math.exp2(s0 - m_val, fastmath=True)
                            p1 = cute.math.exp2(s1 - m_val, fastmath=True)
                            p2 = cute.math.exp2(s2 - m_val, fastmath=True)
                            p3 = cute.math.exp2(s3 - m_val, fastmath=True)
                            l_val = l_val + (p0 + p1) + (p2 + p3)

                            o0, o1, o2, o3, o4, o5, o6, o7 = _dequant_fma8_nvfp4_v(
                                vu0, vs0, p0, o0, o1, o2, o3, o4, o5, o6, o7
                            )
                            o0, o1, o2, o3, o4, o5, o6, o7 = _dequant_fma8_nvfp4_v(
                                vu1, vs1, p1, o0, o1, o2, o3, o4, o5, o6, o7
                            )
                            o0, o1, o2, o3, o4, o5, o6, o7 = _dequant_fma8_nvfp4_v(
                                vu2, vs2, p2, o0, o1, o2, o3, o4, o5, o6, o7
                            )
                            o0, o1, o2, o3, o4, o5, o6, o7 = _dequant_fma8_nvfp4_v(
                                vu3, vs3, p3, o0, o1, o2, o3, o4, o5, o6, o7
                            )
                        else:
                            # Partial causal tail (1, 2, or 3 tokens)
                            for tk in cutlass.range(tail, unroll=1):
                                tok_in_page = tok0 + tk
                                ku = _ld_global_nc_u32(k_b0 + Int64(tk) * tok_stride)
                                vu = _ld_global_nc_u32(v_b0 + Int64(tk) * tok_stride)
                                if cutlass.const_expr(interleaved_kv):
                                    ks = _ld_global_nc_u8(
                                        k_base64
                                        + k_head_off
                                        + Int64(tok_in_page) * tok_stride
                                        + Int64(128)
                                        + lane_sf_off
                                    )
                                    vs = _ld_global_nc_u8(
                                        v_base64
                                        + k_head_off
                                        + Int64(tok_in_page) * tok_stride
                                        + Int64(128)
                                        + lane_sf_off
                                    )
                                else:
                                    ks = _ld_global_nc_u8(
                                        ksf_base64
                                        + sf_head_off
                                        + Int64(tok_in_page) * sf_tok_stride
                                        + lane_sf_off
                                    )
                                    vs_row_off = Int64(
                                        tok0 + Int32(lane_sf_off >> Int64(2))
                                    ) * sf_tok_stride + (
                                        (lane_sf_off & Int64(3)) << Int64(2)
                                    )
                                    vs = _ld_global_nc_u8(
                                        vsf_base64
                                        + sf_head_off
                                        + vs_row_off
                                        + Int64(tk)
                                    )
                                st = (
                                    _warp_sum_f32(
                                        _dequant_dot8_nvfp4(q0, q1, q2, q3, ku, ks)
                                    )
                                    * softmax_scale_log2
                                )
                                if m_val < Float32(-1.0e30):
                                    m_val = st
                                elif st > m_val + Float32(_LAZY_REBASE_LOG2):
                                    alpha = cute.math.exp2(m_val - st, fastmath=True)
                                    m_val = st
                                    l_val = l_val * alpha
                                    o0 = o0 * alpha
                                    o1 = o1 * alpha
                                    o2 = o2 * alpha
                                    o3 = o3 * alpha
                                    o4 = o4 * alpha
                                    o5 = o5 * alpha
                                    o6 = o6 * alpha
                                    o7 = o7 * alpha
                                pt = cute.math.exp2(st - m_val, fastmath=True)
                                l_val = l_val + pt
                                o0, o1, o2, o3, o4, o5, o6, o7 = _dequant_fma8_nvfp4_v(
                                    vu, vs, pt, o0, o1, o2, o3, o4, o5, o6, o7
                                )

        norm_sc = output_scale * cute.math.rcp(
            cute.math.max(l_val, Float32(1.0e-12), ftz=True), approx=True
        )
        p0, p1, p2, p3 = _scale_pack8_f32_to_bf16x2(
            o0, o1, o2, o3, o4, o5, o6, o7, norm_sc
        )

        if cutlass.const_expr(use_split_kv):
            if active_splits > Int32(1):
                logical_kv_idx = Int64(cur_route) * Int64(num_kv_heads) + Int64(cur_hk)
                partial_row = (
                    logical_kv_idx * Int64(splits_kv) + Int64(split_idx)
                ) * Int64(runtime_q_cap_rows) + Int64(warp_idx)
                dst64 = (
                    partial_o_ptr.toint() + partial_row * Int64(512) + Int64(lane * 16)
                )
                _st_global_v4_b32_cs(dst64, p0, p1, p2, p3)
                if lane == Int32(0):
                    lse_val = Float32(-Float32.inf)
                    if l_val > Float32(0.0):
                        lse_val = m_val + cute.math.log2(l_val, fastmath=True)
                    stats_p = cutlass.inttoptr(
                        partial_stats_ptr.toint() + partial_row * Int64(4),
                        mem_space=1,
                        dtype=Float32,
                    )
                    stats_p.store(lse_val, alignment=4)
                prims.barrier_cta_sync(0)
                if (warp_idx == Int32(0)) & (lane == Int32(0)):
                    cnt_addr64 = split_kv_counter_ptr.toint() + logical_kv_idx * Int64(
                        4
                    )
                    prev = _fence_and_atomic_add_s32(cnt_addr64)
                    is_last = prev == (active_splits - Int32(1))
                    smem_flag[Int32(0)] = cutlass.select_(is_last, Int32(1), Int32(0))
                    if is_last:
                        _st_global_relaxed_s32(cnt_addr64, Int32(0))
                prims.barrier_cta_sync(0)
                if Int32(smem_flag[Int32(0)]) != Int32(0):
                    _fused_split_kv_reduce_1pass(
                        warp_idx,
                        lane,
                        cur_route,
                        cur_hk,
                        q_row,
                        active_splits,
                        runtime_q_cap_rows,
                        o_ptr,
                        partial_o_ptr,
                        partial_stats_ptr,
                        heads_q_per_kv=heads_q_per_kv,
                        num_kv_heads=num_kv_heads,
                        splits_kv=splits_kv,
                    )
            else:
                dst64 = o_ptr.toint() + Int64(phys_row) * Int64(512) + Int64(lane * 16)
                _st_global_v4_b32_cs(dst64, p0, p1, p2, p3)
        else:
            dst64 = o_ptr.toint() + Int64(phys_row) * Int64(512) + Int64(lane * 16)
            _st_global_v4_b32_cs(dst64, p0, p1, p2, p3)


@cute.jit
def launch_nvfp4_g1_fast(
    q: cute.Tensor,
    k_cache: cute.Tensor,
    v_cache: cute.Tensor,
    k_sf_cache: cute.Tensor,
    v_sf_cache: cute.Tensor,
    out: cute.Tensor,
    seq_lens_kv: cute.Tensor,
    cu_seqlens_q: cute.Tensor,
    partial_o: cute.Tensor,
    partial_stats: cute.Tensor,
    split_kv_counter: cute.Tensor,
    softmax_scale: Float32,
    output_scale: Float32,
    direct_q1_inputs: tuple,
    stream: cuda_drv.CUstream,
    prims_cfg,
    runtime_q_cap_rows: Int32,
) -> None:
    """Launch the 1-warp-per-head zero-TMEM direct-Q1 NVFP4 kernel."""
    num_routes = Int32(cute.size(seq_lens_kv))
    q1_block_ids = direct_q1_inputs[0]
    q1_block_table = direct_q1_inputs[1]
    q1_t2r = direct_q1_inputs[2]
    q1_pos = direct_q1_inputs[3]
    q1_model_len = Int32(direct_q1_inputs[4])

    softmax_scale_log2 = Float32(softmax_scale * math.log2(math.e))
    grid_x = Int32(prims_cfg.splits_kv) if prims_cfg.use_split_kv else Int32(1)
    grid = (grid_x, Int32(prims_cfg.num_kv_heads), num_routes)
    block_threads = prims_cfg.heads_q_per_kv * 32

    qsa_nvfp4_g1_fast_kernel(
        q.iterator,
        k_cache.iterator,
        v_cache.iterator,
        k_sf_cache.iterator,
        v_sf_cache.iterator,
        out.iterator,
        partial_o.iterator,
        partial_stats.iterator,
        split_kv_counter.iterator,
        cu_seqlens_q.iterator,
        q1_block_ids.iterator,
        Int64(q1_block_ids.stride[0]),
        Int32(q1_block_ids.shape[-1]),
        q1_block_table.iterator,
        Int64(q1_block_table.stride[0]),
        Int32(q1_block_table.shape[1]),
        q1_t2r.iterator,
        q1_pos.iterator,
        q1_model_len,
        softmax_scale_log2,
        output_scale,
        runtime_q_cap_rows,
        prims_cfg.heads_q_per_kv,
        prims_cfg.num_kv_heads,
        prims_cfg.interleaved_kv,
        prims_cfg.use_split_kv,
        prims_cfg.splits_kv,
        prims_cfg.storage_page_size,
        prims_cfg.is_nhd_kv,
        prims_cfg.is_fixed_q1,
    ).launch(
        grid=grid,
        block=[block_threads, 1, 1],
        cluster=[1, 1, 1],
        stream=stream,
        use_pdl=False,
    )


@cute.jit
def _ballot_sync_i32(cond_i32: Int32) -> Int32:
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, {$r0}, 0;\n"
        "  vote.sync.ballot.b32 {$w0}, p, 0xffffffff;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[cond_i32],
    )


@cute.jit
def _st_shared_v4_b32_g1(
    addr: Int32, w0: Int32, w1: Int32, w2: Int32, w3: Int32
) -> None:
    cute.arch.inline_ptx(
        "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, w0, w1, w2, w3],
    )


@cute.jit
def _ld_shared_v4_b32_g1(addr: Int32):
    return cute.arch.inline_ptx(
        "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[addr],
    )


@cute.jit
def _st_shared_b32_g1(addr: Int32, val: Int32) -> None:
    cute.arch.inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[addr, val])


@cute.jit
def _st_shared_f32_g1(addr: Int32, val: Float32) -> None:
    cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[addr, val])


@cute.jit
def _ld_shared_f32_g1(addr: Int32) -> Float32:
    return cute.arch.inline_ptx(
        "ld.shared.f32 {$w0}, [{$r0}];",
        write_only_types=[Float32],
        read_only_args=[addr],
    )


@cute.jit
def _st_shared_v4_f32_g1(
    addr: Int32, f0: Float32, f1: Float32, f2: Float32, f3: Float32
) -> None:
    cute.arch.inline_ptx(
        "st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, f0, f1, f2, f3],
    )


@cute.jit
def _ld_shared_v4_f32_g1(addr: Int32):
    return cute.arch.inline_ptx(
        "ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32, Float32, Float32, Float32],
        read_only_args=[addr],
    )


@cute.jit
def _ldmatrix_x4(addr: Int32):
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[addr],
    )


@cute.jit
def _ldmatrix_x2(addr: Int32):
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{$w0}, {$w1}}, [{$r0}];",
        write_only_types=[Int32, Int32],
        read_only_args=[addr],
    )


@cute.jit
def _ldmatrix_x2_trans(addr: Int32):
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{$w0}, {$w1}}, [{$r0}];",
        write_only_types=[Int32, Int32],
        read_only_args=[addr],
    )


@cute.jit
def _mma_m16n8k16_bf16(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
):
    return cute.arch.inline_ptx(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{{$w0}, {$w1}, {$w2}, {$w3}}, "
        "{{$r0}, {$r1}, {$r2}, {$r3}}, "
        "{{$r4}, {$r5}}, "
        "{{$r6}, {$r7}, {$r8}, {$r9}};",
        write_only_types=[Float32, Float32, Float32, Float32],
        read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
    )


@cute.jit
def _pack_bf16x2_f32(lo: Float32, hi: Float32) -> Int32:
    return cute.arch.inline_ptx(
        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
        write_only_types=[Int32],
        read_only_args=[lo, hi],
    )


@cute.jit
def _sf4_to_bf16x2_g1(sf_word: Int32):
    return cute.arch.inline_ptx(
        """{
            .reg .b16 lo16, hi16;
            .reg .b32 s_lo, s_hi;
            mov.b32 {lo16, hi16}, {$r0};
            cvt.rn.bf16x2.e4m3x2 s_lo, lo16;
            cvt.rn.bf16x2.e4m3x2 s_hi, hi16;
            prmt.b32 {$w0}, s_lo, s_lo, 0x1010;
            prmt.b32 {$w1}, s_lo, s_lo, 0x3232;
            prmt.b32 {$w2}, s_hi, s_hi, 0x1010;
            prmt.b32 {$w3}, s_hi, s_hi, 0x3232;
        }""",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[sf_word],
    )


@cute.jit
def _dequant16_store_swz(
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    sf0: Int32,
    sf1: Int32,
    dst_row: Int32,
    c_base: Int32,
    swz: Int32,
) -> None:
    s0 = dst_row + (((c_base + Int32(0)) ^ swz) << Int32(4))
    s1 = dst_row + (((c_base + Int32(1)) ^ swz) << Int32(4))
    s2 = dst_row + (((c_base + Int32(2)) ^ swz) << Int32(4))
    s3 = dst_row + (((c_base + Int32(3)) ^ swz) << Int32(4))
    cute.arch.inline_ptx(
        """{
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 o0, o1, o2, o3;
            mov.b32 {b0, b1, b2, b3}, {$r0};
            cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r4}; mul.rn.bf16x2 o1, o1, {$r4};
            mul.rn.bf16x2 o2, o2, {$r4}; mul.rn.bf16x2 o3, o3, {$r4};
            st.shared.v4.b32 [{$r6}], {o0, o1, o2, o3};
            mov.b32 {b0, b1, b2, b3}, {$r1};
            cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r4}; mul.rn.bf16x2 o1, o1, {$r4};
            mul.rn.bf16x2 o2, o2, {$r4}; mul.rn.bf16x2 o3, o3, {$r4};
            st.shared.v4.b32 [{$r7}], {o0, o1, o2, o3};
            mov.b32 {b0, b1, b2, b3}, {$r2};
            cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r5}; mul.rn.bf16x2 o1, o1, {$r5};
            mul.rn.bf16x2 o2, o2, {$r5}; mul.rn.bf16x2 o3, o3, {$r5};
            st.shared.v4.b32 [{$r8}], {o0, o1, o2, o3};
            mov.b32 {b0, b1, b2, b3}, {$r3};
            cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r5}; mul.rn.bf16x2 o1, o1, {$r5};
            mul.rn.bf16x2 o2, o2, {$r5}; mul.rn.bf16x2 o3, o3, {$r5};
            st.shared.v4.b32 [{$r9}], {o0, o1, o2, o3};
        }""",
        read_only_args=[w0, w1, w2, w3, sf0, sf1, s0, s1, s2, s3],
    )


@cute.jit
def _load_v_sep_sf4_gmem(group_addr64: Int64, tok_byte: Int32) -> Int32:
    sel = tok_byte * Int32(0x11) + Int32(0x40)
    return cute.arch.inline_ptx(
        """{
            .reg .b32 b0, b1, b2, b3, lo, hi;
            ld.global.nc.v4.b32 {b0, b1, b2, b3}, [{$r0}];
            prmt.b32 lo, b0, b1, {$r1};
            prmt.b32 hi, b2, b3, {$r1};
            prmt.b32 {$w0}, lo, hi, 0x5410;
        }""",
        write_only_types=[Int32],
        read_only_args=[group_addr64, sel],
    )


@cute.jit
def _store_dequant_regs_dhalf_to_smem(
    sKV_g: Int32,
    v_key: Int32,
    q_half: Int32,
    d_half: Int32,
    tok_valid: cutlass.Boolean,
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    w4: Int32,
    w5: Int32,
    w6: Int32,
    w7: Int32,
    sf_w: Int32,
) -> None:
    """Dequantize already-loaded NVFP4 registers -> 0-way XOR-swizzled sKV_g!"""
    dst_row = sKV_g + (v_key << Int32(9))
    swz = v_key & Int32(7)
    sub_slab = (d_half << Int32(1)) | q_half
    c_slab = sub_slab << Int32(3)
    if tok_valid:
        sf0, sf1, sf2, sf3 = _sf4_to_bf16x2_g1(sf_w)
        if q_half == Int32(0):
            _dequant16_store_swz(
                w0, w1, w2, w3, sf0, sf1, dst_row, c_slab + Int32(0), swz
            )
            _dequant16_store_swz(
                w4, w5, w6, w7, sf2, sf3, dst_row, c_slab + Int32(4), swz
            )
        else:
            _dequant16_store_swz(
                w4, w5, w6, w7, sf2, sf3, dst_row, c_slab + Int32(4), swz
            )
            _dequant16_store_swz(
                w0, w1, w2, w3, sf0, sf1, dst_row, c_slab + Int32(0), swz
            )
    else:
        z = Int32(0)
        for j in cutlass.range_constexpr(8):
            _st_shared_v4_b32_g1(
                dst_row + (((c_slab + Int32(j)) ^ swz) << Int32(4)), z, z, z, z
            )


@cute.kernel
def qsa_nvfp4_g1_hmma_kernel(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    k_sf_ptr: cute.Pointer,
    v_sf_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    g_cu_seqlens_q: cute.Pointer,
    g_q1_block_ids: cute.Pointer,
    q1_block_ids_stride: Int64,
    q1_block_topk: Int32,
    g_q1_block_table: cute.Pointer,
    q1_block_table_stride: Int64,
    q1_block_table_width: Int32,
    g_q1_t2r: cute.Pointer,
    g_q1_pos: cute.Pointer,
    q1_model_len: Int32,
    softmax_scale_log2: Float32,
    output_scale: Float32,
    num_routes: Int32,
    heads_q_per_kv: cutlass.Constexpr[int],
    num_kv_heads: cutlass.Constexpr[int],
    interleaved_kv: cutlass.Constexpr[bool],
    num_kv_groups: cutlass.Constexpr[int],
    pack2_q: cutlass.Constexpr[bool],
    storage_page_size: cutlass.Constexpr[int] = 128,
    is_nhd_kv: cutlass.Constexpr[bool] = False,
    is_fixed_q1: cutlass.Constexpr[bool] = False,
) -> None:
    """Single-pass overlapped Q+K+V zero-TMEM zero-O-array mma.sync.m16n8k16 kernel!

    Issues Q, K, AND V global loads concurrently BEFORE the first barrier so all
    L2/DRAM latency collapses into 1 single round-trip!
    When pack2_q=True (Hq/Hkv=8), packs 2 consecutive Q tokens into rows 0..7 & 8..15
    to cut CTA grid in HALF (2 waves -> 1 wave on 16Q/2KV P=0 M=128) with 0 extra MMAs!
    """
    s_kv_bytes = num_kv_groups * 8192
    s_s_bytes = num_kv_groups * 2048
    smem_total = 8192 + s_kv_bytes + s_s_bytes + 512
    smem = cutlass.Array(
        Uint8, smem_total, space=cutlass.AddressSpace.smem, alignment=1024
    )
    smem_base = smem.data_ptr().toint(Int32)
    sQ_base = smem_base
    sKV_base = smem_base + Int32(8192)
    sS_base = smem_base + Int32(8192 + s_kv_bytes)
    sLSE_base = smem_base + Int32(8192 + s_kv_bytes + s_s_bytes)

    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    kv_grp = warp_idx >> Int32(1)
    d_half = warp_idx & Int32(1)
    lane = cute.arch.lane_idx()
    tid = warp_idx * Int32(32) + lane
    g_id = lane >> Int32(2)
    t_id = lane & Int32(3)
    _bid_x, bid_y, bid_z = cute.arch.block_idx()

    cur_hk = Int32(bid_y)
    r0_idx = (Int32(bid_z) << Int32(1)) if pack2_q else Int32(bid_z)
    has_r1 = (r0_idx + Int32(1)) < num_routes if pack2_q else cutlass.Boolean(False)

    q_row0 = (
        r0_idx
        if is_fixed_q1
        else cute.arch.make_warp_uniform(Int32(g_cu_seqlens_q[r0_idx]))
    )
    q_req0 = cute.arch.make_warp_uniform(Int32(g_q1_t2r[q_row0]))
    q_pos0 = cute.arch.make_warp_uniform(Int32(g_q1_pos[q_row0]))
    vis0 = Int32(0)
    if (q_req0 >= Int32(0)) & (q_pos0 >= Int32(0)) & (q_pos0 < q1_model_len):
        vis0 = q_pos0 + Int32(1)

    q_row1 = q_row0
    vis1 = Int32(0)
    if cutlass.const_expr(pack2_q):
        if has_r1:
            q_row1 = (
                (r0_idx + Int32(1))
                if is_fixed_q1
                else cute.arch.make_warp_uniform(
                    Int32(g_cu_seqlens_q[r0_idx + Int32(1)])
                )
            )
            q_req1 = cute.arch.make_warp_uniform(Int32(g_q1_t2r[q_row1]))
            q_pos1 = cute.arch.make_warp_uniform(Int32(g_q1_pos[q_row1]))
            if (q_req1 >= Int32(0)) & (q_pos1 >= Int32(0)) & (q_pos1 < q1_model_len):
                vis1 = q_pos1 + Int32(1)

    # For pack2_q on dense P=0 (vis <= 128 <= block_topk*4), tokens [0..vis_max-1] are contiguous blocks 0..total_blks-1!
    vis_max = cute.math.max(vis0, vis1) if pack2_q else vis0
    complete = cute.math.min(vis_max >> Int32(2), q1_block_topk)
    tail = vis_max & Int32(3)
    total_blks = complete + cutlass.select_(tail > Int32(0), Int32(1), Int32(0))

    # --- STEP 1: Issue Q global loads AND K/V locator resolution + K & V global loads ALL IN PARALLEL! ---
    q_row0_head = q_row0 * Int32(num_kv_heads * heads_q_per_kv) + cur_hk * Int32(
        heads_q_per_kv
    )
    q_row1_head = q_row1 * Int32(num_kv_heads * heads_q_per_kv) + cur_hk * Int32(
        heads_q_per_kv
    )
    eff_q_rows = 16 if (pack2_q or heads_q_per_kv == 16) else 8
    n_threads = num_kv_groups * 64
    q_chunks = eff_q_rows * 32
    q_passes = (q_chunks + n_threads - 1) // n_threads

    # Issue Q LDG.128 into registers (1 or 2 passes -> only 4 or 8 regs!)
    qr_a = Int32(0)
    qc_a = Int32(0)
    qa0 = Int32(0)
    qa1 = Int32(0)
    qa2 = Int32(0)
    qa3 = Int32(0)
    qr_b = Int32(0)
    qc_b = Int32(0)
    qb0 = Int32(0)
    qb1 = Int32(0)
    qb2 = Int32(0)
    qb3 = Int32(0)

    if tid < Int32(q_chunks):
        qr_a = tid >> Int32(5)
        qc_a = tid & Int32(31)
        if cutlass.const_expr(pack2_q):
            q_phys_a = cutlass.select_(
                qr_a < Int32(8), q_row0_head + qr_a, q_row1_head + (qr_a - Int32(8))
            )
        else:
            q_phys_a = q_row0_head + qr_a
        qa0, qa1, qa2, qa3 = _ld_global_nc_v4_b32(
            q_ptr.toint() + Int64(q_phys_a) * Int64(512) + Int64(qc_a << Int32(4))
        )
    if cutlass.const_expr(q_passes >= 2):
        idx_b = tid + Int32(n_threads)
        if idx_b < Int32(q_chunks):
            qr_b = idx_b >> Int32(5)
            qc_b = idx_b & Int32(31)
            if cutlass.const_expr(pack2_q):
                q_phys_b = cutlass.select_(
                    qr_b < Int32(8), q_row0_head + qr_b, q_row1_head + (qr_b - Int32(8))
                )
            else:
                q_phys_b = q_row0_head + qr_b
            qb0, qb1, qb2, qb3 = _ld_global_nc_v4_b32(
                q_ptr.toint() + Int64(q_phys_b) * Int64(512) + Int64(qc_b << Int32(4))
            )

    # Resolve block/phys & issue K AND V global loads BEFORE waiting on Q or barrier!
    sKV_g = sKV_base + (kv_grp << Int32(13))
    w_blk0 = kv_grp << Int32(2)
    v_key = lane >> Int32(1)
    q_half = lane & Int32(1)
    my_b = v_key >> Int32(2)
    my_tk = v_key & Int32(3)
    my_blk = w_blk0 + my_b
    sub_slab = (d_half << Int32(1)) | q_half

    tok_valid = cutlass.Boolean(False)
    tok_valid_lo = cutlass.Boolean(False)
    tok_valid_hi = cutlass.Boolean(False)
    kw0 = Int32(0)
    kw1 = Int32(0)
    kw2 = Int32(0)
    kw3 = Int32(0)
    kw4 = Int32(0)
    kw5 = Int32(0)
    kw6 = Int32(0)
    kw7 = Int32(0)
    ksf = Int32(0)
    vw0 = Int32(0)
    vw1 = Int32(0)
    vw2 = Int32(0)
    vw3 = Int32(0)
    vw4 = Int32(0)
    vw5 = Int32(0)
    vw6 = Int32(0)
    vw7 = Int32(0)
    vsf = Int32(0)

    if w_blk0 < total_blks:
        logical = Int32(-1)
        if my_blk < total_blks:
            if cutlass.const_expr(pack2_q):
                logical = my_blk
                tok_pos = (my_blk << Int32(2)) + my_tk
                tok_valid_lo = tok_pos < vis0
                tok_valid_hi = has_r1 & (tok_pos < vis1)
                tok_valid = tok_valid_lo | tok_valid_hi
            elif (vis0 >> Int32(2)) <= q1_block_topk:
                # Dense causal fast path (vis0 <= 4*block_topk): logical == my_blk, ZERO g_q1_block_ids load!
                logical = my_blk
                tok_pos = (my_blk << Int32(2)) + my_tk
                tok_valid = tok_pos < vis0
                tok_valid_lo = tok_valid
            else:
                if my_blk < complete:
                    cand = Int32(
                        g_q1_block_ids[
                            Int64(q_row0) * q1_block_ids_stride + Int64(my_blk)
                        ]
                    )
                    if (cand >= Int32(0)) & (cand < (vis0 >> Int32(2))):
                        logical = cand
                        tok_valid = cutlass.Boolean(True)
                elif tail > Int32(0):
                    logical = vis0 >> Int32(2)
                    tok_valid = my_tk < tail
                tok_valid_lo = tok_valid

        if tok_valid & (logical >= Int32(0)):
            if cutlass.const_expr(
                ((storage_page_size // 4) & ((storage_page_size // 4) - 1)) == 0
            ):
                sp = logical >> Int32(((storage_page_size // 4).bit_length() - 1))
                sub = logical & Int32(((storage_page_size // 4) - 1))
            else:
                sp = logical // Int32(storage_page_size // 4)
                sub = logical - sp * Int32(storage_page_size // 4)
            phys = Int32(-1)
            if (q_req0 >= Int32(0)) & (sp < q1_block_table_width):
                phys = Int32(
                    g_q1_block_table[Int64(q_req0) * q1_block_table_stride + Int64(sp)]
                )
            if phys >= Int32(0):
                row_bytes = Int64(144) if interleaved_kv else Int64(128)
                tok0 = sub << Int32(2)
                if cutlass.const_expr(is_nhd_kv):
                    tok_abs = Int64(phys * Int32(storage_page_size) + tok0 + my_tk)
                    row_off64 = (
                        tok_abs * Int64(num_kv_heads) + Int64(cur_hk)
                    ) * row_bytes
                    ksf_off64 = (tok_abs * Int64(num_kv_heads) + Int64(cur_hk)) * Int64(
                        16
                    ) + Int64(sub_slab << Int32(2))
                    vsf_off64 = (
                        Int64(phys * Int32(storage_page_size) + tok0 + sub_slab)
                        * Int64(num_kv_heads)
                        + Int64(cur_hk)
                    ) * Int64(16)
                else:
                    page_head_idx = Int64(phys * Int32(num_kv_heads) + cur_hk)
                    row_off64 = (
                        page_head_idx * (Int64(storage_page_size) * row_bytes)
                        + Int64(tok0 + my_tk) * row_bytes
                    )
                    sf_head_off64 = page_head_idx * Int64(storage_page_size * 16)
                    ksf_off64 = (
                        sf_head_off64
                        + Int64((tok0 + my_tk) << Int32(4))
                        + Int64(sub_slab << Int32(2))
                    )
                    vsf_off64 = (
                        sf_head_off64
                        + Int64(tok0 << Int32(4))
                        + Int64(sub_slab << Int32(4))
                    )
                k_row64 = k_ptr.toint() + row_off64
                v_row64 = v_ptr.toint() + row_off64
                slab_off64 = Int64(sub_slab << Int32(5))
                if cutlass.const_expr(interleaved_kv):
                    ksf = _ld_global_nc_u32(
                        k_row64 + Int64(128) + Int64(sub_slab << Int32(2))
                    )
                    vsf = _ld_global_nc_u32(
                        v_row64 + Int64(128) + Int64(sub_slab << Int32(2))
                    )
                else:
                    ksf = _ld_global_nc_u32(k_sf_ptr.toint() + ksf_off64)
                    vsf = _load_v_sep_sf4_gmem(v_sf_ptr.toint() + vsf_off64, my_tk)
                kw0, kw1, kw2, kw3 = _ld_global_nc_v4_b32(k_row64 + slab_off64)
                kw4, kw5, kw6, kw7 = _ld_global_nc_v4_b32(
                    k_row64 + slab_off64 + Int64(16)
                )
                vw0, vw1, vw2, vw3 = _ld_global_nc_v4_b32(v_row64 + slab_off64)
                vw4, vw5, vw6, vw7 = _ld_global_nc_v4_b32(
                    v_row64 + slab_off64 + Int64(16)
                )
            else:
                tok_valid = cutlass.Boolean(False)
                tok_valid_lo = cutlass.Boolean(False)
                tok_valid_hi = cutlass.Boolean(False)

    # Now store Q -> sQ AND dequantize K -> sKV_g, then ONE SINGLE barrier_cta_sync(0)!
    if tid < Int32(q_chunks):
        _st_shared_v4_b32_g1(
            sQ_base + (qr_a << Int32(9)) + ((qc_a ^ (qr_a & Int32(7))) << Int32(4)),
            qa0,
            qa1,
            qa2,
            qa3,
        )
    if cutlass.const_expr(q_passes >= 2):
        if (tid + Int32(n_threads)) < Int32(q_chunks):
            _st_shared_v4_b32_g1(
                sQ_base + (qr_b << Int32(9)) + ((qc_b ^ (qr_b & Int32(7))) << Int32(4)),
                qb0,
                qb1,
                qb2,
                qb3,
            )

    bm = _ballot_sync_i32(cutlass.select_(tok_valid, Int32(1), Int32(0)))
    bm_lo = (
        _ballot_sync_i32(cutlass.select_(tok_valid_lo, Int32(1), Int32(0)))
        if pack2_q
        else bm
    )
    bm_hi = (
        _ballot_sync_i32(cutlass.select_(tok_valid_hi, Int32(1), Int32(0)))
        if pack2_q
        else bm
    )
    if bm != Int32(0):
        _store_dequant_regs_dhalf_to_smem(
            sKV_g,
            v_key,
            q_half,
            d_half,
            tok_valid,
            kw0,
            kw1,
            kw2,
            kw3,
            kw4,
            kw5,
            kw6,
            kw7,
            ksf,
        )

    prims.barrier_cta_sync(0)

    lse_lo = Float32(_NEG_INF_F32)
    lse_hi = Float32(_NEG_INF_F32)

    if bm != Int32(0):
        # 2) Half-D QK^T (8 K-steps x 2 N-tiles = 16 mma.sync)
        q_row_ld = (lane & Int32(7)) + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
        q_c_hi = (lane >> Int32(4)) & Int32(1)
        q_swz = q_row_ld & Int32(7)
        k_row_ld = lane & Int32(7)
        k_c_hi = (lane >> Int32(3)) & Int32(1)
        k_swz = k_row_ld & Int32(7)
        ks_base = d_half << Int32(4)

        s00 = Float32(0.0)
        s01 = Float32(0.0)
        s02 = Float32(0.0)
        s03 = Float32(0.0)
        s10 = Float32(0.0)
        s11 = Float32(0.0)
        s12 = Float32(0.0)
        s13 = Float32(0.0)
        for ks in cutlass.range_constexpr(8):
            qc = ks_base + Int32(ks * 2) + q_c_hi
            qa0_m, qa1_m, qa2_m, qa3_m = _ldmatrix_x4(
                sQ_base + (q_row_ld << Int32(9)) + ((qc ^ q_swz) << Int32(4))
            )
            kc = ks_base + Int32(ks * 2) + k_c_hi
            kc_swz_off = (kc ^ k_swz) << Int32(4)
            kb0, kb1 = _ldmatrix_x2(sKV_g + (k_row_ld << Int32(9)) + kc_swz_off)
            s00, s01, s02, s03 = _mma_m16n8k16_bf16(
                qa0_m, qa1_m, qa2_m, qa3_m, kb0, kb1, s00, s01, s02, s03
            )
            kb2, kb3 = _ldmatrix_x2(
                sKV_g + ((k_row_ld + Int32(8)) << Int32(9)) + kc_swz_off
            )
            s10, s11, s12, s13 = _mma_m16n8k16_bf16(
                qa0_m, qa1_m, qa2_m, qa3_m, kb2, kb3, s10, s11, s12, s13
            )

        # Combine D-half 0 & D-half 1 QK^T (1 pair barrier)
        sS_my = (
            sS_base + (kv_grp << Int32(11)) + (d_half << Int32(10)) + (lane << Int32(5))
        )
        sS_peer = (
            sS_base
            + (kv_grp << Int32(11))
            + ((d_half ^ Int32(1)) << Int32(10))
            + (lane << Int32(5))
        )
        _st_shared_v4_f32_g1(sS_my, s00, s01, s10, s11)
        if cutlass.const_expr(eff_q_rows == 16):
            _st_shared_v4_f32_g1(sS_my + Int32(16), s02, s03, s12, s13)
        prims.barrier_cta_sync(kv_grp + Int32(1), thread_count=64)
        p_s00, p_s01, p_s10, p_s11 = _ld_shared_v4_f32_g1(sS_peer)
        s00 = s00 + p_s00
        s01 = s01 + p_s01
        s10 = s10 + p_s10
        s11 = s11 + p_s11
        if cutlass.const_expr(eff_q_rows == 16):
            p_s02, p_s03, p_s12, p_s13 = _ld_shared_v4_f32_g1(sS_peer + Int32(16))
            s02 = s02 + p_s02
            s03 = s03 + p_s03
            s12 = s12 + p_s12
            s13 = s13 + p_s13

        # 3) Single-pass Softmax over 16 keys (independent bm_lo / bm_hi for pack2_q!)
        v0 = ((bm_lo >> (t_id << Int32(2))) & Int32(1)) != Int32(0)
        v1 = ((bm_lo >> ((t_id << Int32(2)) + Int32(2))) & Int32(1)) != Int32(0)
        v4 = ((bm_lo >> (Int32(16) + (t_id << Int32(2)))) & Int32(1)) != Int32(0)
        v5 = ((bm_lo >> (Int32(18) + (t_id << Int32(2)))) & Int32(1)) != Int32(0)

        pa0 = Int32(0)
        pa2 = Int32(0)
        if bm_lo != Int32(0):
            s00 = cutlass.select_(v0, s00 * softmax_scale_log2, Float32(_NEG_INF_F32))
            s01 = cutlass.select_(v1, s01 * softmax_scale_log2, Float32(_NEG_INF_F32))
            s10 = cutlass.select_(v4, s10 * softmax_scale_log2, Float32(_NEG_INF_F32))
            s11 = cutlass.select_(v5, s11 * softmax_scale_log2, Float32(_NEG_INF_F32))
            m_lo = cute.math.max(
                cute.math.max(s00, s01, ftz=True),
                cute.math.max(s10, s11, ftz=True),
                ftz=True,
            )
            m_lo = cute.math.max(
                m_lo,
                Float32(prims.shfl_sync(0xFFFFFFFF, m_lo, 1, 0x1F, prims.Shfl.BFLY)),
                ftz=True,
            )
            m_lo = cute.math.max(
                m_lo,
                Float32(prims.shfl_sync(0xFFFFFFFF, m_lo, 2, 0x1F, prims.Shfl.BFLY)),
                ftz=True,
            )
            p00 = cutlass.select_(
                v0, cute.math.exp2(s00 - m_lo, fastmath=True), Float32(0.0)
            )
            p01 = cutlass.select_(
                v1, cute.math.exp2(s01 - m_lo, fastmath=True), Float32(0.0)
            )
            p10 = cutlass.select_(
                v4, cute.math.exp2(s10 - m_lo, fastmath=True), Float32(0.0)
            )
            p11 = cutlass.select_(
                v5, cute.math.exp2(s11 - m_lo, fastmath=True), Float32(0.0)
            )
            l_lo = (p00 + p01) + (p10 + p11)
            l_lo = l_lo + Float32(
                prims.shfl_sync(0xFFFFFFFF, l_lo, 1, 0x1F, prims.Shfl.BFLY)
            )
            l_lo = l_lo + Float32(
                prims.shfl_sync(0xFFFFFFFF, l_lo, 2, 0x1F, prims.Shfl.BFLY)
            )
            inv_l_lo = cute.math.rcp(
                cute.math.max(l_lo, Float32(1.0e-12), ftz=True), approx=True
            )
            lse_lo = m_lo + cute.math.log2(l_lo, fastmath=True)
            pa0 = _pack_bf16x2_f32(p00 * inv_l_lo, p01 * inv_l_lo)
            pa2 = _pack_bf16x2_f32(p10 * inv_l_lo, p11 * inv_l_lo)

        pa1 = Int32(0)
        pa3 = Int32(0)
        if cutlass.const_expr(eff_q_rows == 16):
            if bm_hi != Int32(0):
                u0 = ((bm_hi >> (t_id << Int32(2))) & Int32(1)) != Int32(0)
                u1 = ((bm_hi >> ((t_id << Int32(2)) + Int32(2))) & Int32(1)) != Int32(0)
                u4 = ((bm_hi >> (Int32(16) + (t_id << Int32(2)))) & Int32(1)) != Int32(
                    0
                )
                u5 = ((bm_hi >> (Int32(18) + (t_id << Int32(2)))) & Int32(1)) != Int32(
                    0
                )
                s02 = cutlass.select_(
                    u0, s02 * softmax_scale_log2, Float32(_NEG_INF_F32)
                )
                s03 = cutlass.select_(
                    u1, s03 * softmax_scale_log2, Float32(_NEG_INF_F32)
                )
                s12 = cutlass.select_(
                    u4, s12 * softmax_scale_log2, Float32(_NEG_INF_F32)
                )
                s13 = cutlass.select_(
                    u5, s13 * softmax_scale_log2, Float32(_NEG_INF_F32)
                )
                m_hi = cute.math.max(
                    cute.math.max(s02, s03, ftz=True),
                    cute.math.max(s12, s13, ftz=True),
                    ftz=True,
                )
                m_hi = cute.math.max(
                    m_hi,
                    Float32(
                        prims.shfl_sync(0xFFFFFFFF, m_hi, 1, 0x1F, prims.Shfl.BFLY)
                    ),
                    ftz=True,
                )
                m_hi = cute.math.max(
                    m_hi,
                    Float32(
                        prims.shfl_sync(0xFFFFFFFF, m_hi, 2, 0x1F, prims.Shfl.BFLY)
                    ),
                    ftz=True,
                )
                p02 = cutlass.select_(
                    u0, cute.math.exp2(s02 - m_hi, fastmath=True), Float32(0.0)
                )
                p03 = cutlass.select_(
                    u1, cute.math.exp2(s03 - m_hi, fastmath=True), Float32(0.0)
                )
                p12 = cutlass.select_(
                    u4, cute.math.exp2(s12 - m_hi, fastmath=True), Float32(0.0)
                )
                p13 = cutlass.select_(
                    u5, cute.math.exp2(s13 - m_hi, fastmath=True), Float32(0.0)
                )
                l_hi = (p02 + p03) + (p12 + p13)
                l_hi = l_hi + Float32(
                    prims.shfl_sync(0xFFFFFFFF, l_hi, 1, 0x1F, prims.Shfl.BFLY)
                )
                l_hi = l_hi + Float32(
                    prims.shfl_sync(0xFFFFFFFF, l_hi, 2, 0x1F, prims.Shfl.BFLY)
                )
                inv_l_hi = cute.math.rcp(
                    cute.math.max(l_hi, Float32(1.0e-12), ftz=True), approx=True
                )
                lse_hi = m_hi + cute.math.log2(l_hi, fastmath=True)
                pa1 = _pack_bf16x2_f32(p02 * inv_l_hi, p03 * inv_l_hi)
                pa3 = _pack_bf16x2_f32(p12 * inv_l_hi, p13 * inv_l_hi)

        # 4) ZERO global loads for V! Dequantize already-loaded vw0..vw7 straight into sKV_g!
        _store_dequant_regs_dhalf_to_smem(
            sKV_g,
            v_key,
            q_half,
            d_half,
            tok_valid,
            vw0,
            vw1,
            vw2,
            vw3,
            vw4,
            vw5,
            vw6,
            vw7,
            vsf,
        )
        cute.arch.sync_warp()

        # 5) Zero-O-array PV: pre-normalized P x V streams straight back into sKV_g!
        v_key_ld = lane & Int32(15)
        v_swz = v_key_ld & Int32(7)
        nd_base = d_half << Int32(4)
        row_lo_base = sKV_g + (g_id << Int32(9))
        row_hi_base = sKV_g + ((g_id + Int32(8)) << Int32(9))
        for nd in cutlass.range_constexpr(16):
            c_nd = nd_base + Int32(nd)
            vb0, vb1 = _ldmatrix_x2_trans(
                sKV_g + (v_key_ld << Int32(9)) + ((c_nd ^ v_swz) << Int32(4))
            )
            d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                pa0,
                pa1,
                pa2,
                pa3,
                vb0,
                vb1,
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            off_b = (((c_nd ^ g_id) << Int32(2)) | t_id) << Int32(2)
            _st_shared_b32_g1(row_lo_base + off_b, _pack_bf16x2_f32(d0, d1))
            if cutlass.const_expr(eff_q_rows == 16):
                _st_shared_b32_g1(row_hi_base + off_b, _pack_bf16x2_f32(d2, d3))

    if (d_half == Int32(0)) & (t_id == Int32(0)):
        _st_shared_f32_g1(sLSE_base + ((kv_grp * Int32(16) + g_id) << Int32(2)), lse_lo)
        if cutlass.const_expr(eff_q_rows == 16):
            _st_shared_f32_g1(
                sLSE_base + ((kv_grp * Int32(16) + g_id + Int32(8)) << Int32(2)), lse_hi
            )

    prims.barrier_cta_sync(0)

    # --- Epilogue: Merge num_kv_groups partials in parallel -> direct STG.128! ---
    num_warps = num_kv_groups * 2
    merge_passes = (eff_q_rows + num_warps - 1) // num_warps
    col_byte_off = Int64(lane << Int32(4))
    for mp in cutlass.range_constexpr(merge_passes):
        r = Int32(mp * num_warps) + warp_idx
        row_live = (
            (r < Int32(eff_q_rows)) & (has_r1 | (r < Int32(8)))
            if pack2_q
            else (r < Int32(eff_q_rows))
        )
        if row_live:
            lse_w = Float32(_NEG_INF_F32)
            if lane < Int32(num_kv_groups):
                lse_w = _ld_shared_f32_g1(
                    sLSE_base + ((lane * Int32(16) + r) << Int32(2))
                )
            m_max = lse_w
            if cutlass.const_expr(num_kv_groups == 8):
                m_max = cute.math.max(
                    m_max,
                    Float32(
                        prims.shfl_sync(0xFFFFFFFF, m_max, 4, 0x1F, prims.Shfl.BFLY)
                    ),
                    ftz=True,
                )
            m_max = cute.math.max(
                m_max,
                Float32(prims.shfl_sync(0xFFFFFFFF, m_max, 2, 0x1F, prims.Shfl.BFLY)),
                ftz=True,
            )
            m_max = cute.math.max(
                m_max,
                Float32(prims.shfl_sync(0xFFFFFFFF, m_max, 1, 0x1F, prims.Shfl.BFLY)),
                ftz=True,
            )

            w_l = Float32(0.0)
            if (lane < Int32(num_kv_groups)) & (lse_w > Float32(-1.0e30)):
                w_l = cute.math.exp2(lse_w - m_max, fastmath=True)
            w_sum = w_l
            if cutlass.const_expr(num_kv_groups == 8):
                w_sum = w_sum + Float32(
                    prims.shfl_sync(0xFFFFFFFF, w_sum, 4, 0x1F, prims.Shfl.BFLY)
                )
            w_sum = w_sum + Float32(
                prims.shfl_sync(0xFFFFFFFF, w_sum, 2, 0x1F, prims.Shfl.BFLY)
            )
            w_sum = w_sum + Float32(
                prims.shfl_sync(0xFFFFFFFF, w_sum, 1, 0x1F, prims.Shfl.BFLY)
            )
            inv_ws = cute.math.rcp(
                cute.math.max(w_sum, Float32(1.0e-12), ftz=True), approx=True
            )
            nw = w_l * inv_ws

            a0 = Float32(0.0)
            a1 = Float32(0.0)
            a2 = Float32(0.0)
            a3 = Float32(0.0)
            a4 = Float32(0.0)
            a5 = Float32(0.0)
            a6 = Float32(0.0)
            a7 = Float32(0.0)
            swz_off = (lane ^ (r & Int32(7))) << Int32(4)
            for g in cutlass.range_constexpr(num_kv_groups):
                ww = Float32(
                    prims.shfl_sync(0xFFFFFFFF, nw, Int32(g), 0x1F, prims.Shfl.IDX)
                )
                if ww > Float32(0.0):
                    q0, q1, q2, q3 = _ld_shared_v4_b32_g1(
                        sKV_base + Int32(g * 8192) + (r << Int32(9)) + swz_off
                    )
                    a0, a1, a2, a3, a4, a5, a6, a7 = _bf16x2_fma8_accum(
                        q0, q1, q2, q3, ww, a0, a1, a2, a3, a4, a5, a6, a7
                    )
            p0, p1, p2, p3 = _scale_pack8_f32_to_bf16x2(
                a0, a1, a2, a3, a4, a5, a6, a7, output_scale
            )
            if cutlass.const_expr(pack2_q):
                out_phys_row = cutlass.select_(
                    r < Int32(8), q_row0_head + r, q_row1_head + (r - Int32(8))
                )
            else:
                out_phys_row = q_row0_head + r
            _st_global_v4_b32_cs(
                o_ptr.toint() + Int64(out_phys_row) * Int64(512) + col_byte_off,
                p0,
                p1,
                p2,
                p3,
            )


@cute.jit
def launch_nvfp4_g1_hmma(
    q: cute.Tensor,
    k_cache: cute.Tensor,
    v_cache: cute.Tensor,
    k_sf_cache: cute.Tensor,
    v_sf_cache: cute.Tensor,
    out: cute.Tensor,
    seq_lens_kv: cute.Tensor,
    cu_seqlens_q: cute.Tensor,
    softmax_scale: Float32,
    output_scale: Float32,
    direct_q1_inputs: tuple,
    stream: cuda_drv.CUstream,
    prims_cfg,
    num_kv_groups: cutlass.Constexpr[int] = 4,
    pack2_q: cutlass.Constexpr[bool] = False,
) -> None:
    """Launch the single-pass overlapped Q+K+V zero-TMEM warp-HMMA direct-Q1 kernel."""
    num_routes = Int32(cute.size(seq_lens_kv))
    q1_block_ids = direct_q1_inputs[0]
    q1_block_table = direct_q1_inputs[1]
    q1_t2r = direct_q1_inputs[2]
    q1_pos = direct_q1_inputs[3]
    q1_model_len = Int32(direct_q1_inputs[4])

    softmax_scale_log2 = Float32(softmax_scale * math.log2(math.e))
    grid_z = ((num_routes + Int32(1)) >> Int32(1)) if pack2_q else num_routes
    qsa_nvfp4_g1_hmma_kernel(
        q.iterator,
        k_cache.iterator,
        v_cache.iterator,
        k_sf_cache.iterator,
        v_sf_cache.iterator,
        out.iterator,
        cu_seqlens_q.iterator,
        q1_block_ids.iterator,
        Int64(q1_block_ids.stride[0]),
        Int32(q1_block_ids.shape[-1]),
        q1_block_table.iterator,
        Int64(q1_block_table.stride[0]),
        Int32(q1_block_table.shape[1]),
        q1_t2r.iterator,
        q1_pos.iterator,
        q1_model_len,
        softmax_scale_log2,
        output_scale,
        num_routes,
        prims_cfg.heads_q_per_kv,
        prims_cfg.num_kv_heads,
        prims_cfg.interleaved_kv,
        num_kv_groups,
        pack2_q,
        prims_cfg.storage_page_size,
        prims_cfg.is_nhd_kv,
        prims_cfg.is_fixed_q1,
    ).launch(
        grid=(Int32(1), Int32(prims_cfg.num_kv_heads), grid_z),
        block=[num_kv_groups * 64, 1, 1],
        cluster=[1, 1, 1],
        min_blocks_per_mp=1,
        stream=stream,
        use_pdl=False,
    )
