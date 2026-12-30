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
"""One-sided Q or K pass for GQA with per-block valid lengths and a basis shared per KV head. See prep/qk_pass.py."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass.utils import SmemAllocator
from cutlass.experimental import cuda as tma_cuda, primitives as prims
from flashinfer.cute_dsl.attention.deco_attention.common.expmath import (
    f2u,
)
from flashinfer.cute_dsl.attention.deco_attention.common.mem import (
    gptr,
    load_invariant,
    load_vector,
    mbar_wait,
    sptr,
    store_vector,
)
from flashinfer.cute_dsl.attention.deco_attention.constants import (
    QPRE,
)
from flashinfer.cute_dsl.attention.deco_attention.sm120.ptx.shared import (
    mma_bf16,
    st_global_b32_v2_hint,
)
from flashinfer.cute_dsl.attention.deco_attention.sm120.valid_len import valid_len
from ..prep.layout import K_BYTES
from ..prep.qk_pass import (
    QK_THREADS,
    QK_WARPS,
    SQ_INPUT,
    SQ_MBAR,
    SQ_RED,
    SQ_SIGNS,
    SQ_STG,
    SQ_TOTAL,
    SQ_UTS,
    STG_ROW,
    STG_W,
    TILE_SCALES,
    _body_block,
    _emit,
    _quant_block,
    _read_input,
    _stage_input,
    _store_compact_k64,
    _store_rows,
    _store_tile,
)


@cute.kernel
def qk_kernel(
    qmap: cutlass.GridConstant[tma_cuda.TensorMap],
    kmap: cutlass.GridConstant[tma_cuda.TensorMap],
    had_p: Int64,
    ut_p: Int64,
    q4_p: Int64,
    k4_p: Int64,
    prov_p: Int64,
    gmax_p: Int64,
    B: Int32,
    S: Int32,
    H: Int32,
    T: Int32,
    ncta: Int32,
    lens_p,
    *,
    tile_pitch: cutlass.Constexpr = None,
    compact_k64: cutlass.Constexpr = False,
    wait_for_basis: cutlass.Constexpr = False,
    single_side: cutlass.Constexpr = None,
    gqa=None,
):
    """Pack 64 rows at a time, with one head and Q/K side per CTA."""
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    g = lane >> 2
    t = lane & 3
    smem = SmemAllocator()
    buf = smem.allocate_array(Uint32, SQ_TOTAL // 4, byte_alignment=1024)
    sb = Int32(buf.toint())
    sign_base = sb + SQ_SIGNS
    uts = sb + SQ_UTS
    stg = sb + SQ_STG + warp * STG_W
    sst = stg + 16 * STG_ROW
    red = sb + SQ_RED
    BH = B * H
    if cutlass.const_expr(single_side is None):
        ctas_per_head_side = ncta // (2 * BH)
        side_head = cta // ctas_per_head_side
        side = side_head // BH
        bh = side_head - side * BH
    else:
        ctas_per_head_side = ncta // BH
        side_head = cta // ctas_per_head_side
        side = Int32(single_side)
        bh = side_head
    local_cta = cta - side_head * ctas_per_head_side
    bb = bh // H
    hh = bh - bb * H
    basis_head = bh
    if cutlass.const_expr(gqa is not None):
        kv_heads, group_size, row_counts = gqa
        if cutlass.const_expr(single_side == 0):
            basis_head = bb * kv_heads + hh // group_size
    item_lo = (local_cta * (2 * T)) // ctas_per_head_side
    item_hi = ((local_cta + 1) * (2 * T)) // ctas_per_head_side
    mbar = sptr(Int64, sb + SQ_MBAR, 8)
    input_tile = sptr(Uint8, sb + SQ_INPUT, 1024)
    if tid == 0:
        cute.arch.mbarrier_init(mbar, 1)
        if side == 0:
            prims.prefetch_tensormap(qmap.get_ptr())
        else:
            prims.prefetch_tensormap(kmap.get_ptr())
    cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()
    if tid == 0 and item_lo < item_hi:
        _stage_input(qmap, kmap, side, input_tile, mbar, hh, item_lo * 64, bb)

    # The first column of Hd contains its fixed row signs.
    for i in cutlass.range_constexpr(128 // QK_THREADS):
        ch = i * QK_THREADS + tid
        sign = load_invariant(Uint16, had_p + Int64(ch) * 256)
        cute.arch.store(sptr(Uint16, sign_base + ch * 2), sign)
    cute.arch.sync_threads()
    masks = cute.make_rmem_tensor((16,), Uint32)
    for a in cutlass.range_constexpr(8):
        pair = load_vector(sptr(Uint32, sign_base + (4 * a + t) * 8, 8), 2)
        masks[2 * a] = pair[0] & Uint32(0x80008000)
        masks[2 * a + 1] = pair[1] & Uint32(0x80008000)

    # The H16 entry for input channel c and output channel j has sign
    # (-1)^popcount(c & j). Each B word consists of two BF16 entries.
    both_signs = Uint32(0x80008000)
    common_sign = Uint32(cute.arch.popc(Uint32((t << 2) & g)) & 1) * both_signs
    h0 = Uint32(0x3F803F80) ^ common_sign ^ (Uint32(g & 1) << Uint32(31))
    h1 = h0 ^ (Uint32((g >> 1) & 1) * both_signs)
    extra_sign = Uint32(t >> 1) * both_signs
    h16 = (h0, h1, h0 ^ extra_sign, h1 ^ extra_sign)

    gm = cute.make_rmem_tensor((3,), Float32)
    gm.fill(0.0)
    nv = valid_len(lens_p, bb, S)
    pre = Float32(cutlass.select_(side != 0, Float32(1.0), Float32(QPRE)))
    output_codes = Int64(cutlass.select_(side != 0, k4_p, q4_p))
    af = cute.make_rmem_tensor((32,), Uint32)
    warp_input = sb + SQ_INPUT + warp * 16 * 256

    for item in cutlass.range(item_lo, item_hi, unroll=1):
        mbar_wait(sb + SQ_MBAR, (item - item_lo) & 1)
        tok0 = item * 64 + warp * 16
        tile_end = nv
        if cutlass.const_expr(gqa is not None):
            valid_rows = load_invariant(
                Int32, row_counts.toint() + Int64(bb * 2 * T + item) * 4
            )
            tile_end = item * 64 + valid_rows
        _read_input(af, warp_input, g, t, tok0, tile_end)
        cute.arch.sync_threads()  # the next TMA overwrites all warps' input rows
        if tid == 0 and item + 1 < item_hi:
            _stage_input(qmap, kmap, side, input_tile, mbar, hh, (item + 1) * 64, bb)
        tile = item >> 1
        half = item & 1
        warp_in_tile = warp + half * 4
        pbase = prov_p + (Int64(side_head) * Int64(T) + Int64(tile)) * (2 * TILE_SCALES)
        if tile * 128 < nv:
            pq = cute.make_rmem_tensor((16,), Float32)
            pd = cute.make_rmem_tensor((16,), Float32)
            pq.fill(0.0)
            pd.fill(0.0)
            gb = Float32(0.0)
            # stage 1: z_a = x_a (diag(s_a) H16), 16-channel blocks
            yv = cute.make_rmem_tensor((64,), Float32)
            for a in cutlass.range_constexpr(8):
                s0 = masks[2 * a]
                s1 = masks[2 * a + 1]
                aa = [
                    af[4 * a] ^ s0,
                    af[4 * a + 2] ^ s0,
                    af[4 * a + 1] ^ s1,
                    af[4 * a + 3] ^ s1,
                ]
                for n in cutlass.range_constexpr(2):
                    r = mma_bf16([Float32(0.0)] * 4, aa, [h16[n * 2], h16[n * 2 + 1]])
                    for e in cutlass.range_constexpr(4):
                        yv[a * 8 + n * 4 + e] = r[e]
            # stage 2: 8-point FWHT across the blocks, per in-block position
            for pos in cutlass.range_constexpr(8):
                for hstep in (1, 2, 4):
                    for a in cutlass.range_constexpr(8):
                        if (a & hstep) == 0:
                            u0 = yv[a * 8 + pos]
                            u1 = yv[(a + hstep) * 8 + pos]
                            yv[a * 8 + pos] = u0 + u1
                            yv[(a + hstep) * 8 + pos] = u0 - u1
            if item == item_lo:
                # U is produced by the preceding launch. Input TMA and the
                # entire first Hadamard rotation are independent of it.
                if cutlass.const_expr(wait_for_basis):
                    prims.griddepcontrol(prims.GridDepAction.WAIT)
                for i in cutlass.range_constexpr(512 // QK_THREADS):
                    idx = i * QK_THREADS + tid
                    basis_row = idx >> 4
                    cc = idx & 15
                    addr = (
                        ut_p
                        + (Int64(basis_head) * 4096 + Int64(basis_row * 128 + cc * 8))
                        * 2
                    )
                    basis_vals = load_vector(gptr(Uint32, addr, 16), 4, cop="cg")
                    store_vector(
                        sptr(Uint32, uts + basis_row * 272 + cc * 16, 16), basis_vals
                    )
                cute.arch.sync_threads()
            for bo in cutlass.range_constexpr(8):
                x = [yv[bo * 8 + i] * pre for i in range(8)]
                gb = cute.arch.fmax(gb, _body_block(bo, x, pq, pd, uts, stg, sst, g, t))
            # compensation channels: Q [dq U | q1 U], K [k1 U | dk U]; gc: the larger block scale of either half
            gc = [Float32(0.0)] * 2
            for ci in cutlass.range_constexpr(2):
                for bp in cutlass.range_constexpr(2):
                    nb = 2 * bp
                    v = [Float32(0.0)] * 8
                    for e in cutlass.range_constexpr(4):
                        pqa = pq[4 * nb + e]
                        pqb = pq[4 * (nb + 1) + e]
                        pda = pd[4 * nb + e]
                        pdb = pd[4 * (nb + 1) + e]
                        if ci == 0:
                            v[e] = Float32(cutlass.select_(side != 0, pqa, pda))
                            v[4 + e] = Float32(cutlass.select_(side != 0, pqb, pdb))
                        else:
                            v[e] = Float32(cutlass.select_(side != 0, pda, pqa))
                            v[4 + e] = Float32(cutlass.select_(side != 0, pdb, pqb))
                    cw0, sc0, *_ = _quant_block(v[0], v[1], v[4], v[5])
                    cw1, sc1, *_ = _quant_block(v[2], v[3], v[6], v[7])
                    gc[ci] = cute.arch.fmax(gc[ci], cute.arch.fmax(sc0, sc1))
                    _emit(stg, sst, g, t, Int32(8 + 2 * ci + bp), cw0, cw1, sc0, sc1)
            groups = (gb, gc[0], gc[1])
            for j in cutlass.range_constexpr(3):
                gm[j] = cute.arch.fmax(gm[j], groups[j])
            cute.arch.sync_warp()
            # codes: 16 rows x 128 B (tile_pitch: K' to the tile images that many bytes apart from k4_p, zero past S)
            if cutlass.const_expr(compact_k64):
                if side == 0:
                    _store_rows(stg, lane, tok0, q4_p, bb, hh, S, H)
                else:
                    tile_base = k4_p + Int64(bh * T + tile) * (2 * K_BYTES)
                    _store_compact_k64(stg, lane, warp_in_tile, tile_base)
            elif cutlass.const_expr(tile_pitch is None):
                _store_rows(stg, lane, tok0, output_codes, bb, hh, S, H)
            elif side == 0:
                _store_rows(stg, lane, tok0, q4_p, bb, hh, S, H)
            else:
                _store_tile(
                    stg,
                    lane,
                    warp_in_tile,
                    tok0,
                    k4_p + Int64(bh * T + tile) * tile_pitch,
                    S,
                )
            # provisional scales: 16 rows x 3 atoms x 8 B
            for m in cutlass.range_constexpr(2):
                idx = lane + 32 * m
                if idx < 48:
                    rl = idx // 3
                    at = idx - rl * 3
                    sv = load_vector(sptr(Uint32, sst + rl * 24 + at * 8, 8), 2)
                    rw = warp_in_tile * 16 + rl
                    st_global_b32_v2_hint(
                        pbase + (at * 512 + (rw & 31) * 16 + (rw >> 5) * 4) * 2,
                        sv[0],
                        sv[1],
                        "evict_last",
                    )
            cute.arch.sync_warp()
        else:
            # The encode pass reads both halves, even for fully masked tiles.
            for i in cutlass.range(tid, TILE_SCALES // 8, QK_THREADS, unroll=1):
                store_vector(
                    gptr(Uint32, pbase + Int64(i * 16 + half * 8), 8),
                    (Uint32(0), Uint32(0)),
                )
    for i in cutlass.range_constexpr(3):
        # All group scales are nonnegative and therefore ordered by their FP32 bits.
        mv = cute.arch.warp_redux_sync(f2u(gm[i]), "max")
        if lane == 0:
            cute.arch.store(sptr(Uint32, red + (warp * 4 + i) * 4), mv)
    cute.arch.sync_threads()
    if tid < 3:
        mv = Uint32(0)
        for wi in cutlass.range_constexpr(QK_WARPS):
            mv = cutlass.max(
                mv, cute.arch.load(sptr(Uint32, red + (wi * 4 + tid) * 4), Uint32)
            )
        if cutlass.const_expr(single_side is None):
            side_ctas = ncta // 2
            cta_in_side = cta - side * side_ctas
            group = side * 3 + tid
        else:
            side_ctas = ncta
            cta_in_side = cta
            group = tid
        dst = gmax_p + (Int64(group) * Int64(side_ctas) + Int64(cta_in_side)) * 4
        cute.arch.store(gptr(Uint32, dst), mv)
