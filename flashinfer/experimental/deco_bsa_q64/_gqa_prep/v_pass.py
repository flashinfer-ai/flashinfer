# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""V scan and V pass for GQA with per-block valid lengths and optional centering. See prep/v_pass.py."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.utils import SmemAllocator
from flashinfer.cute_dsl.attention.deco_attention.common.expmath import (
    bf16x2,
    e4m3x4,
    pow2_ceil_448,
)
from flashinfer.cute_dsl.attention.deco_attention.common.mem import (
    gptr,
    load_invariant,
    store_vector,
)
from flashinfer.cute_dsl.attention.deco_attention.sm120.prep.basis import (
    EIG_THREADS,
    bf16_f32,
    group16,
    key_count,
    scan_max,
    store_slot,
    SM_RED,
)
from flashinfer.cute_dsl.attention.deco_attention.sm120.ptx.fp8pv import (
    st_global_cs_b32_v2_pred,
)
from flashinfer.cute_dsl.attention.deco_attention.sm120.ptx.shared import (
    ld_global_nc_b32_hint_pred,
)
from flashinfer.cute_dsl.attention.deco_attention.sm120.valid_len import valid_len
from flashinfer.cute_dsl.attention.deco_attention.sm120.fp8pv.scan import (
    bf16_nonfinite,
    e4m3_nan,
    flag_tile,
)
from ..prep.basis_stacked import tok_addr
from ..prep.v_pass import (
    V_THREADS,
    _tile_fold,
    image_base,
    mean_offset,
    tile_mean,
    value_offset,
)


@cute.jit
def _vscan_gs(
    v_p: Int64,
    vmax_p: Int64,
    B: Int32,
    S: Int32,
    H: Int32,
    VP: Int32,
    VH: Int32,
    cta: Int32,
    ncta: Int32,
    tid: Int32,
    sb: Int32,
    lens_p,
    block_sizes=None,
    skip_v_mean_compensation: cutlass.Constexpr = False,
):
    """Scan all of V for max|v - vbar|, grid-stride, and write slot cta.
    Item = (batch, tile, head, 8-channel chunk, 16-key group), the 8 groups of a tile in lanes 8 j .. 8 j + 7: a warp
    takes 32 consecutive items, so its lanes run the same iterations."""
    T = (S + 127) >> 7
    nitems = B * T * H * 128
    mx = Float32(0.0)
    for it in cutlass.range(
        cta * EIG_THREADS + tid, nitems, ncta * EIG_THREADS, unroll=1
    ):
        grp = it & 7
        cc = (it >> 3) & 15
        rest = it >> 7
        hh = rest % H
        rest = rest // H
        tt = rest % T
        bb = rest // T
        k0 = tt * 128 + 16 * grp
        nk = valid_len(lens_p, bb, S)
        if cutlass.const_expr(block_sizes is not None):
            block = k0 // 64
            valid = load_invariant(
                Int32, block_sizes.toint() + Int64(bb * 2 * T + block) * 4
            )
            nk = block * 64 + valid
        cnt = key_count(k0, nk)
        base = tok_addr(v_p, bb, cutlass.min(k0, S - 1), hh, S, VP, VH) + Int64(cc * 16)
        # with lengths: a tile without a valid key is skipped
        live = cutlass.const_expr(lens_p is None) or tt * 128 < nk
        if live:
            sums, vmx, vmn = group16(base, Int64(VP), cnt)
            if cutlass.const_expr(skip_v_mean_compensation):
                for c in cutlass.range_constexpr(8):
                    peak = cute.arch.fmax(vmx[c], -vmn[c])
                    mx = cute.arch.fmax(
                        mx, Float32(cutlass.select_(cnt > 0, peak, Float32(0.0)))
                    )
            else:
                mx = _tile_fold(sums, vmx, vmn, cnt, mx)
    store_slot(mx, tid, sb, vmax_p, cta)


@cute.kernel
def v_kernel(
    v_p: Int64,
    vmax_p: Int64,
    v8_p: Int64,
    vmean_p: Int64,
    v8s_p: Int64,
    flags_p: Int64,
    S: Int32,
    H: Int32,
    VP: Int32,
    VH: Int32,
    T: Int32,
    nspare: Int32,
    nitems: Int32,
    ncta: Int32,
    lens_p,
    block_sizes=None,
    skip_v_mean_compensation: cutlass.Constexpr = False,
):
    """Run the V pass as its own launch, one 128-key tile of one (batch, head) per iteration; lens_p as in _vpass.
    Thread = (16-key group, 8-channel chunk), the groups of the tile in lanes 8 j .. 8 j + 7: 16 x 16 bytes
    per thread."""
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    smem = SmemAllocator()
    buf = smem.allocate_array(Uint32, 64, byte_alignment=128)
    red = Int32(buf.toint())
    v8s = pow2_ceil_448(scan_max(vmax_p, nspare, tid, red, None, V_THREADS, False))
    if cta == 0 and tid == 0:
        cute.arch.store(gptr(Float32, v8s_p), v8s)
    i8 = cute.math.rcp(v8s)
    lane = tid & 31
    warp = tid >> 5
    grp = lane & 7
    cc = (lane >> 3) + 4 * warp
    rstride = Int64(VP)
    item_lo = (cta * nitems) // ncta
    item_hi = ((cta + 1) * nitems) // ncta
    for item in cutlass.range(item_lo, item_hi, unroll=1):
        bh = item // T
        tile = item - bh * T
        bb = bh // H
        hh = bh - bb * H
        k0 = tile * 128 + 16 * grp
        cnt_s = key_count(k0, S)
        nk = valid_len(lens_p, bb, S)
        cnt = cnt_s if cutlass.const_expr(lens_p is None) else key_count(k0, nk)
        if cutlass.const_expr(block_sizes is not None):
            block = k0 // 64
            valid = load_invariant(
                Int32, block_sizes.toint() + Int64(bb * 2 * T + block) * 4
            )
            cnt = key_count(k0, block * 64 + valid)
        kb = cutlass.min(k0, S - 1)
        base = tok_addr(v_p, bb, kb, hh, S, VP, VH) + Int64(cc * 16)
        live = cutlass.const_expr(lens_p is None) or tile * 128 < nk
        if live:
            image = image_base(v8_p, bh, T, tile, grp)
            if cutlass.const_expr(skip_v_mean_compensation):
                mf = [Float32(0.0)] * 8
                bad = Int32(0)
            else:
                wv = cute.make_rmem_tensor((64,), Uint32)
                sums = [Float32(0.0)] * 8
                for kk in cutlass.range_constexpr(16):
                    w = ld_global_nc_b32_hint_pred(
                        base + rstride * kk, Int32(kk < cnt), "evict_first", 4
                    )
                    for e in cutlass.range_constexpr(4):
                        wv[kk * 4 + e] = w[e]
                        sums[2 * e] = sums[2 * e] + bf16_f32(w[e], 0)
                        sums[2 * e + 1] = sums[2 * e + 1] + bf16_f32(w[e], 1)
                mf = tile_mean(sums, cnt)
                # v_mean = vbar / v8_scale (exact), 8 channels = 16 bytes
                mean_dst = image + mean_offset(grp, cc * 16)
                mean_words = [
                    bf16x2(mf[2 * e] * i8, mf[2 * e + 1] * i8) for e in range(4)
                ]
                store_vector(gptr(Uint32, mean_dst, 16), mean_words, cop="cs")
                bad = bf16_nonfinite(mean_words[0]) | bf16_nonfinite(mean_words[1])
                bad = (
                    bad | bf16_nonfinite(mean_words[2]) | bf16_nonfinite(mean_words[3])
                )
            # E4M3 (V - vbar) / v8_scale: 8 channels per key = 8 bytes
            group_row = (grp & 3) * 16
            for kk in cutlass.range_constexpr(16):
                if cutlass.const_expr(skip_v_mean_compensation):
                    w4 = ld_global_nc_b32_hint_pred(
                        base + rstride * kk, Int32(kk < cnt), "evict_first", 4
                    )
                else:
                    w4 = [wv[kk * 4 + e] for e in range(4)]
                lo = e4m3x4(
                    (bf16_f32(w4[0], 0) - mf[0]) * i8,
                    (bf16_f32(w4[0], 1) - mf[1]) * i8,
                    (bf16_f32(w4[1], 0) - mf[2]) * i8,
                    (bf16_f32(w4[1], 1) - mf[3]) * i8,
                )
                hi = e4m3x4(
                    (bf16_f32(w4[2], 0) - mf[4]) * i8,
                    (bf16_f32(w4[2], 1) - mf[5]) * i8,
                    (bf16_f32(w4[3], 0) - mf[6]) * i8,
                    (bf16_f32(w4[3], 1) - mf[7]) * i8,
                )
                if cutlass.const_expr(lens_p is not None or block_sizes is not None):
                    lo = Uint32(cutlass.select_(kk < cnt, lo, Uint32(0)))
                    hi = Uint32(cutlass.select_(kk < cnt, hi, Uint32(0)))
                v8b = image + value_offset(group_row + kk, cc * 8)
                st_global_cs_b32_v2_pred(v8b, lo, hi, Int32(kk < cnt_s))
                bad = bad | e4m3_nan(lo) | e4m3_nan(hi)
            flag_tile(flags_p, bh, tile, T, bad)
        # the threads of the CTA start the next item together
        cute.arch.sync_threads()


@cute.kernel
def scan_blocked_v(
    v_p: Int64,
    vmax_p: Int64,
    B: Int32,
    S: Int32,
    H: Int32,
    VP: Int32,
    VH: Int32,
    ncta: Int32,
    block_sizes,
    skip_v_mean_compensation: cutlass.Constexpr = False,
):
    """Reduce the centered or uncentered V range over valid keys only."""
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    allocator = SmemAllocator()
    scratch = allocator.allocate_array(Uint32, (SM_RED + 128) // 4, byte_alignment=128)
    _vscan_gs(
        v_p,
        vmax_p,
        B,
        S,
        H,
        VP,
        VH,
        cta,
        ncta,
        tid,
        Int32(scratch.toint()),
        None,
        block_sizes,
        skip_v_mean_compensation,
    )
