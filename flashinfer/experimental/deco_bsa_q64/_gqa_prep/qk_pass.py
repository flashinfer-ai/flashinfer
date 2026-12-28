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
"""Q'/K' pass of the sm_120 preparation: rotation, NVFP4 body and compensation channels, per 16-token warp tile.

* Per tile: the Hadamard rotation, NVFP4 of the 8 body blocks, the projections of q1 (the dequantized body) and dq
  (its quantization residual) on the basis U (their A fragments come from the accumulators of the rotation), NVFP4
  of the 4 compensation blocks.
* Outputs: codes through a per-warp smem stage, provisional (unencoded) block scales as BF16 in the final atom
  layout, per-CTA group maxima (the encode launch turns them into the group scales and the UE4M3 bytes).
* One TMA transfer stages the next 64 input rows while all warps quantize their current rows.
  The shared loads preserve the A-fragment order used by the rotation: in k-step a, logical k = 2t + e maps to
  channel 16a + 4t + e, and k = 2t + 8 + e maps to channel 16a + 4t + 2 + e.
* Fast path (the fixed host rotation Hd is diag(s) x Sylvester H128 = H8 (x) H16): one MMA per 16-channel block against
  H16 after applying the frozen signs to the BF16 input by XOR, then an 8-point FWHT across the blocks in registers (every thread holds the
  same in-block positions of all eight blocks).
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass.utils import SmemAllocator
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import cuda as tma_cuda, primitives as prims

from flashinfer.cute_dsl.attention.deco_attention.common.ptx import asm
from flashinfer.cute_dsl.attention.deco_attention.common.expmath import (
    bf16x2,
    f2u,
    round_m3,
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
    E2M1_MAX,
    QK_CHANNELS,
    QK_SCALE_ATOMS,
    QPRE,
)
from flashinfer.cute_dsl.attention.deco_attention.sm120.ptx.shared import (
    e2m1x2_to_f32x2,
    f32x4_to_e2m1x4,
    mma_bf16,
    st_global_b32_v2_hint,
)
from flashinfer.cute_dsl.attention.deco_attention.sm120.valid_len import valid_len
from flashinfer.cute_dsl.attention.deco_attention.sm120.prep.basis import row_addr


QK_THREADS = 128
QK_WARPS = QK_THREADS // 32
# block scales of a key tile of Q' or K': one per token and 16 channels, in the atom layout of the QK MMA
TILE_SCALES = QK_SCALE_ATOMS * 512
K_CHUNKS = QK_CHANNELS // 32
K_ARRAY = 128 * 16

# Shared memory holds H16, U, the per-warp code, scale and input stages, and the group-max reduction.
SQ_SIGNS = 0  # 128 BF16 row signs of Hd.
SQ_UTS = 256  # 32 rows x 272 B
SQ_STG = SQ_UTS + 8704
STG_ROW = 112
STG_W = 16 * (STG_ROW + 24)
SQ_RED = SQ_STG + QK_WARPS * STG_W
SQ_MBAR = SQ_RED + 128
SQ_INPUT = ((SQ_MBAR + 8 + 1023) // 1024) * 1024
SQ_TOTAL = SQ_INPUT + QK_WARPS * 16 * 256


@cute.jit
def _quant_block(x0: Float32, x1: Float32, x2: Float32, x3: Float32):
    """One 16-channel NVFP4 block spread over a quad (4 values per thread).
    Returns (code word: low byte = (x1,x0), high byte = (x3,x2); scale; dequantized x0..x3)."""
    a0, a1, a2, a3 = (cute.math.abs(x) for x in (x0, x1, x2, x3))
    am = cute.arch.fmax(cute.arch.fmax(a0, a1), cute.arch.fmax(a2, a3))
    am = cute.arch.fmax(Float32(0.0), am)
    am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, offset=1))
    am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, offset=2))
    sc = round_m3(am * Float32(1.0 / E2M1_MAX))
    inv = Float32(
        cutlass.select_(sc > Float32(1e-30), cute.arch.rcp_approx(sc), Float32(0.0))
    )
    cw = f32x4_to_e2m1x4(x0 * inv, x1 * inv, x2 * inv, x3 * inv)
    d0, d1 = e2m1x2_to_f32x2(cw & Uint32(0xFF))
    d2, d3 = e2m1x2_to_f32x2(cw >> Uint32(8))
    return cw, sc, d0 * sc, d1 * sc, d2 * sc, d3 * sc


@cute.jit
def _emit(
    stg: Int32,
    sst: Int32,
    g: Int32,
    t: Int32,
    blk: Int32,
    cw0: Uint32,
    cw1: Uint32,
    sc0: Float32,
    sc1: Float32,
):
    """codes of rows g / g+8 for block blk (bytes 8 blk + t, 8 blk + 4 + t), scales by thread blk % 4."""
    cute.arch.store(sptr(Uint8, stg + g * STG_ROW + 8 * blk + t), cw0.to(Uint8))
    cute.arch.store(
        sptr(Uint8, stg + g * STG_ROW + 8 * blk + 4 + t), (cw0 >> Uint32(8)).to(Uint8)
    )
    cute.arch.store(sptr(Uint8, stg + (g + 8) * STG_ROW + 8 * blk + t), cw1.to(Uint8))
    cute.arch.store(
        sptr(Uint8, stg + (g + 8) * STG_ROW + 8 * blk + 4 + t),
        (cw1 >> Uint32(8)).to(Uint8),
    )
    if t == (blk & 3):
        cute.arch.store(
            sptr(Uint16, sst + (g * 12 + blk) * 2), (f2u(sc0) >> Uint32(16)).to(Uint16)
        )
        cute.arch.store(
            sptr(Uint16, sst + ((g + 8) * 12 + blk) * 2),
            (f2u(sc1) >> Uint32(16)).to(Uint16),
        )


def _body_block(bo, x, pq, pd, uts, stg, sst, g, t):
    """Trace-time helper: quantize body block bo (x[0..7]: n-tile 0 c0..c3, n-tile 1 c0..c3), emit it, and
    accumulate its projections q1 U -> pq, dq U -> pd. Returns the larger of its two block scales."""
    cw0, sc0, d00, d01, d02, d03 = _quant_block(x[0], x[1], x[4], x[5])
    cw1, sc1, d10, d11, d12, d13 = _quant_block(x[2], x[3], x[6], x[7])
    _emit(stg, sst, g, t, Int32(bo), cw0, cw1, sc0, sc1)
    aq = [bf16x2(d00, d01), bf16x2(d10, d11), bf16x2(d02, d03), bf16x2(d12, d13)]
    ad = [
        bf16x2(x[0] - d00, x[1] - d01),
        bf16x2(x[2] - d10, x[3] - d11),
        bf16x2(x[4] - d02, x[5] - d03),
        bf16x2(x[6] - d12, x[7] - d13),
    ]
    for n in range(4):
        ub = uts + (8 * n + g) * 272 + (16 * bo + 2 * t) * 2
        bv = [
            cute.arch.load(sptr(Uint32, ub), Uint32),
            cute.arch.load(sptr(Uint32, ub + 16), Uint32),
        ]
        r1 = mma_bf16([pq[4 * n], pq[4 * n + 1], pq[4 * n + 2], pq[4 * n + 3]], aq, bv)
        r2 = mma_bf16([pd[4 * n], pd[4 * n + 1], pd[4 * n + 2], pd[4 * n + 3]], ad, bv)
        for e in range(4):
            pq[4 * n + e] = r1[e]
            pd[4 * n + e] = r2[e]
    return cute.arch.fmax(sc0, sc1)


@cute.jit
def make_input_map(base, B, S, H, token_pitch, head_pitch):
    return tma_cuda.create_tensor_map_tiled(
        base,
        cutlass.BFloat16,
        (64, 2, H, S, B),
        (
            8,
            Int64(head_pitch) // 16,
            Int64(token_pitch) // 16,
            Int64(S) * Int64(token_pitch) // 16,
        ),
        (64, 2, 1, QK_WARPS * 16, 1),
        swizzle=tma_cuda.TensorMapSwizzle.s128b,
    )


@dsl_user_op
def _input_cache_policy(*, loc=None, ip=None):
    return asm(
        "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
        (),
        Int64,
        side_effects=False,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _stage_input(qmap, kmap, side, dst, mbar, head, token, batch):
    # The tensor map's modes are (channel within panel, panel, head, token, batch).
    coords = (0, 0, head, token, batch)
    cute.arch.mbarrier_arrive_and_expect_tx(mbar, QK_WARPS * 16 * 256)
    policy = _input_cache_policy()
    if side == 0:
        prims.cp_async_bulk_tensor_shared_cta_global(
            dst, qmap.get_ptr(), coords, mbar, l2_cache_hint=policy
        )
    else:
        prims.cp_async_bulk_tensor_shared_cta_global(
            dst, kmap.get_ptr(), coords, mbar, l2_cache_hint=policy
        )


def _read_input(af, base, g, t, row0, nv):
    # Each row has two 128-byte panels, and SW128 XORs the panel's
    # linear index modulo 8 into the 16-byte shared address sector.
    live0 = row0 + g < nv
    live1 = row0 + g + 8 < nv
    for a in range(8):
        panel = a >> 2
        slot = ((4 * a + t) ^ ((g & 3) << 2) ^ (panel << 1)) * 8
        wa = load_vector(sptr(Uint32, base + g * 256 + slot, 8), 2)
        wb = load_vector(sptr(Uint32, base + (g + 8) * 256 + slot, 8), 2)
        af[4 * a] = Uint32(cutlass.select_(live0, wa[0], Uint32(0)))
        af[4 * a + 1] = Uint32(cutlass.select_(live0, wa[1], Uint32(0)))
        af[4 * a + 2] = Uint32(cutlass.select_(live1, wb[0], Uint32(0)))
        af[4 * a + 3] = Uint32(cutlass.select_(live1, wb[1], Uint32(0)))


@cute.jit
def _store_rows(stg, lane, tok0, dst, bb, hh, S, H):
    for m in cutlass.range_constexpr(4):
        idx = lane + 32 * m
        rl = idx >> 3
        chn = idx & 7
        wv = [Uint32(0)] * 4
        if chn < 6:
            wv = load_vector(sptr(Uint32, stg + rl * STG_ROW + chn * 16, 16), 4)
        tok = tok0 + rl
        if tok < S:
            row_dst = row_addr(dst, bb, tok, hh, S, H, 128) + chn * 16
            store_vector(gptr(Uint32, row_dst, 16), wv, cop="cs")


def ntile_row(r):
    rp = r & 31
    return (
        8 * (8 * (r >> 6) + 4 * ((r >> 5) & 1) + ((rp & 7) >> 1))
        + 2 * (rp >> 3)
        + (rp & 1)
    )


def _store_tile(stg, lane, warp, tok0, kimg, S):
    """Store the warp's staged K' rows in the tile image at kimg: K_CHUNKS arrays of 128 16-byte rows, n-tile order."""
    rl = lane & 15
    chn = lane >> 4
    src = stg + rl * STG_ROW + chn * 16
    key_dst = kimg + (chn * K_ARRAY + ntile_row(warp * 16 + rl) * 16)
    for m in range(K_CHUNKS // 2):
        wv = load_vector(sptr(Uint32, src + 32 * m, 16), 4)
        kv = [Uint32(cutlass.select_(tok0 + rl < S, w, Uint32(0))) for w in wv]
        store_vector(gptr(Uint32, key_dst + 2 * K_ARRAY * m, 16), kv, cop="cs")


from .layout import KA_BYTES, K_BYTES, K_STEPS


def _store_compact_k64(stg, lane, warp_in_tile, tile_base):
    """Write an NVFP4 K64 tile in the attention bulk-copy layout."""
    token = warp_in_tile * 16 + (lane >> 1)
    row = token & 63
    chunk = lane & 1
    source = stg + (lane >> 1) * STG_ROW + chunk * 16
    tile = tile_base + Int64(token >> 6) * K_BYTES
    dst = tile + row * 32 + (chunk ^ ((row >> 2) & 1)) * 16
    for atom in range(K_STEPS):
        words = load_vector(sptr(Uint32, source + atom * 32, 16), 4)
        store_vector(gptr(Uint32, dst + atom * KA_BYTES, 16), words, cop="cs")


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
