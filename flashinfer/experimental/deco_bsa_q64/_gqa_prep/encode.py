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
"""Encode launch of the sm_120 preparation: the Q/K group scales from the group maxima of the Q'/K' pass, the
score-scale floor (2^msl, by growing the Q group scales), score_scale, and the UE4M3 Q'/K' block scales from the
provisional BF16 scales."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.utils import SmemAllocator

from flashinfer.cute_dsl.attention.deco_attention.common.expmath import (
    e4m3x4,
    f2u,
    pow2_ceil_448,
    u2f,
)
from flashinfer.cute_dsl.attention.deco_attention.common.mem import (
    gptr,
    load_vector,
    sptr,
    store_vector,
)
from flashinfer.cute_dsl.attention.deco_attention.sm120.prep.basis import bf16_f32
from .qk_pass import TILE_SCALES
from .layout import K_BYTES, K_CODE_BYTES

ENCODE_THREADS = 256
TILE_CHUNKS = TILE_SCALES // 8  # 8-scale chunks of a key tile


@cute.kernel
def encode_kernel(
    prov_p: Int64,
    gmax_p: Int64,
    qsf_p: Int64,
    ksf_p: Int64,
    score_scale_p: Int64,
    B: Int32,
    H: Int32,
    T: Int32,
    nqk_cta: Int32,
    msl: Int32,
    ncta: Int32,
    *,
    tile_pitch: cutlass.Constexpr = None,
    compact_k64: cutlass.Constexpr = False,
    gqa=None,
):
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    smem = SmemAllocator()
    buf = smem.allocate_array(Uint32, 6, byte_alignment=16)
    red = Int32(buf.toint())
    # One warp reduces each group, reading contiguous columns of CTA maxima.
    if warp < 6:
        if cutlass.const_expr(gqa is None):
            side_ctas = nqk_cta // 2
            base = gmax_p + Int64(warp) * Int64(side_ctas) * 4
        else:
            q_ctas, k_ctas, _, _ = gqa
            is_k = warp >= 3
            side_ctas = Int32(cutlass.select_(is_k, k_ctas, q_ctas))
            offset = Int32(
                cutlass.select_(is_k, 3 * q_ctas + (warp - 3) * k_ctas, warp * q_ctas)
            )
            base = gmax_p + Int64(offset) * 4
        bits = Uint32(0)
        for i in cutlass.range(lane, side_ctas, 32, unroll=1):
            bits = cutlass.max(
                bits, cute.arch.load(gptr(Uint32, base + Int64(i) * 4), Uint32)
            )
        bits = cute.arch.warp_redux_sync(bits, "max")
        if lane == 0:
            cute.arch.store(sptr(Uint32, red + warp * 4), bits)
    cute.arch.sync_threads()
    gmv = [u2f(cute.arch.load(sptr(Uint32, red + j * 4), Uint32)) for j in range(6)]
    gq = [pow2_ceil_448(gmv[j]) for j in range(3)]
    gk = [pow2_ceil_448(gmv[3 + j]) for j in range(3)]
    prod = cute.arch.fmax(cute.arch.fmax(gq[0] * gk[0], gq[1] * gk[1]), gq[2] * gk[2])
    minp = u2f(Uint32((127 + 7 + msl) << 23))
    ep = Int32(f2u(prod) >> Uint32(23))
    em = Int32(f2u(minp) >> Uint32(23))
    raise_ = Int32(prod < minp)
    gap = em - ep
    up = u2f(Uint32((127 + ((gap + 1) >> 1)) << 23))
    upf = Float32(cutlass.select_(raise_ != 0, up, Float32(1.0)))
    gq = [x * upf for x in gq]
    prod = Float32(cutlass.select_(raise_ != 0, minp, prod))
    if cta == 0 and tid == 0:
        score_scale = prod * Float32(1.0 / 128.0)
        cute.arch.store(gptr(Float32, score_scale_p), score_scale)
    iq = [cute.math.rcp(x) for x in gq]
    ik = [x * cute.math.rcp(prod) for x in gq]
    # provisional BF16 scales -> UE4M3 bytes, 8 per thread-iteration (tile_pitch: the pitch of the K' tiles from ksf_p)
    if cutlass.const_expr(gqa is None):
        per_side = B * H * T * TILE_CHUNKS
        nch = 2 * per_side
    else:
        _, _, per_side, k_chunks = gqa
        nch = per_side + k_chunks
    for i in cutlass.range(
        cta * ENCODE_THREADS + tid, nch, ncta * ENCODE_THREADS, unroll=1
    ):
        side = Int32(i >= per_side)
        li = i - side * per_side
        atom = (li % TILE_CHUNKS) >> 6
        w = load_vector(gptr(Uint32, prov_p + Int64(i) * 16, 16), 4)
        f = [Float32(0.0)] * 8
        for e in cutlass.range_constexpr(4):
            f[2 * e] = bf16_f32(w[e], 0)
            f[2 * e + 1] = bf16_f32(w[e], 1)
        d = [Float32(cutlass.select_(side != 0, ik[j], iq[j])) for j in range(3)]
        db = Float32(cutlass.select_(atom == 2, d[1], d[0]))
        dc = Float32(cutlass.select_(atom == 2, d[2], d[0]))
        lo = e4m3x4(f[0] * db, f[1] * db, f[2] * dc, f[3] * dc)
        hi = e4m3x4(f[4] * db, f[5] * db, f[6] * dc, f[7] * dc)
        if side == 0:
            store_vector(gptr(Uint32, qsf_p + Int64(li) * 8, 8), (lo, hi))
        elif cutlass.const_expr(compact_k64):
            # K128 scale rows interleave the two K64 halves in groups of eight bytes.
            chunk = li % TILE_CHUNKS
            image = 2 * (li // TILE_CHUNKS) + (chunk & 1)
            dst = ksf_p + Int64(image) * K_BYTES + K_CODE_BYTES + (chunk >> 1) * 8
            store_vector(gptr(Uint32, dst, 8), (lo, hi))
        elif cutlass.const_expr(tile_pitch is None):
            store_vector(gptr(Uint32, ksf_p + Int64(li) * 8, 8), (lo, hi))
        else:
            ktile = ksf_p + Int64(li // TILE_CHUNKS) * tile_pitch
            store_vector(gptr(Uint32, ktile + (li % TILE_CHUNKS) * 8, 8), (lo, hi))
