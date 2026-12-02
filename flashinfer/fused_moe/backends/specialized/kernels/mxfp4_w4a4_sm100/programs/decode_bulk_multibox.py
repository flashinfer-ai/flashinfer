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
# mypy: ignore-errors
# (CuTe DSL kernel bodies: DSL scalar types such as Int32 annotate traced parameters.)

"""Small-batch decode pipeline for intermediate sizes above 512 (at most 256 local
assignments): routing + quantisation, permutation scatter, GEMM1 and GEMM2 that load only the
valid A boxes of each expert tile, BF16 finalize.

SIMT helper kernels (CuTe DSL): routing + MXFP4 activation quantisation (+ expert scan in the last
CTA), permutation scatter, fp32 -> bf16 finalize.
"""

import functools
import struct

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Float32, Uint8, const_expr, range_constexpr
from cutlass.cutlass_dsl import T as MT, dsl_user_op
from cutlass._mlir.dialects import llvm

INV6 = struct.unpack("f", struct.pack("f", 1.0 / 6.0))[0]
BM = 128  # GEMM M tile (rows per expert tile)


@dsl_user_op
def f32_bits(x, *, loc=None, ip=None):
    return Int32(
        llvm.bitcast(MT.i32(), Float32(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@dsl_user_op
def bits_f32(b, *, loc=None, ip=None):
    return Float32(
        llvm.bitcast(MT.f32(), Int32(b).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@dsl_user_op
def tanh_approx(a, *, loc=None, ip=None):
    return Float32(
        llvm.inline_asm(
            MT.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def cvt_e2m1x8(x0, x1, x2, x3, x4, x5, x6, x7, *, loc=None, ip=None):
    """8 fp32 -> 8 E2M1 codes packed in an int32 (element 0 in the lowest nibble), RNE, satfinite."""
    args = [
        Float32(x).ir_value(loc=loc, ip=ip) for x in (x0, x1, x2, x3, x4, x5, x6, x7)
    ]
    return Int32(
        llvm.inline_asm(
            MT.i32(),
            args,
            "{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;\n\t"
            "mov.b32 $0, {b0, b1, b2, b3};\n\t}",
            "=r,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def st_global_v4_evict_last(ptr, a, b, c, d, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)]
        + [Int32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        "{\n"
        ".reg .b64 pol;\n"
        "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
        "st.global.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, pol;\n"
        "}",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def bulk_reduce_add_f32(gaddr, saddr, nbytes: int, *, loc=None, ip=None):
    """cp.reduce.async.bulk (global += shared), fp32 add, bulk_group completion."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip),
            Int32(saddr).ir_value(loc=loc, ip=ip),
        ],
        f"cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [$0], [$1], {nbytes};",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def red_add_v4_f32(addr, a, b, c, d, *, loc=None, ip=None):
    """red.global.add.v4.f32 (no return value)."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
        "red.relaxed.gpu.global.add.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def bulk_commit(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "cp.async.bulk.commit_group;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def bulk_wait_read0(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "cp.async.bulk.wait_group.read 0;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def bulk_wait0(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "cp.async.bulk.wait_group 0;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def quant32(v, words):
    """v: rmem (32,) Float32 -> words: rmem (4,) Int32 packed E2M1 (elem 2j low nibble);
    returns UE8M0 scale byte (Int32) with the FlashInfer mxfp4_quantize rule."""
    m = cute.make_rmem_tensor((16,), Float32)
    for i in range_constexpr(16):
        m[i] = cute.arch.fmax(
            cute.arch.fmax(v[2 * i], -v[2 * i]),
            cute.arch.fmax(v[2 * i + 1], -v[2 * i + 1]),
        )
    for i in range_constexpr(8):
        m[i] = cute.arch.fmax(m[2 * i], m[2 * i + 1])
    for i in range_constexpr(4):
        m[i] = cute.arch.fmax(m[2 * i], m[2 * i + 1])
    amax = cute.arch.fmax(cute.arch.fmax(m[0], m[1]), cute.arch.fmax(m[2], m[3]))
    sf = amax * Float32(INV6)
    bits = f32_bits(sf)
    b = ((bits >> 23) & 0xFF) + Int32((bits & 0x7FFFFF) != 0)
    inv = bits_f32((Int32(254) - b) << 23)
    for w in range_constexpr(4):
        words[w] = cvt_e2m1x8(
            v[8 * w] * inv,
            v[8 * w + 1] * inv,
            v[8 * w + 2] * inv,
            v[8 * w + 3] * inv,
            v[8 * w + 4] * inv,
            v[8 * w + 5] * inv,
            v[8 * w + 6] * inv,
            v[8 * w + 7] * inv,
        )
    return b


@cute.jit
def warp_argmax(bv, bi):
    for off in (16, 8, 4, 2, 1):
        ov = cute.arch.shuffle_sync_bfly(bv, offset=off)
        oi = cute.arch.shuffle_sync_bfly(bi, offset=off)
        take = (ov > bv) | ((ov == bv) & (oi < bi))
        bv = Float32(cutlass.select_(take, ov, bv))
        bi = Int32(cutlass.select_(take, oi, bi))
    return bv, bi


@cute.jit
def fkey(f):
    """fp32 -> int32 key with the same total order (signed compare)."""
    b = f32_bits(f)
    return Int32(cutlass.select_(b >= 0, b, b ^ Int32(0x7FFFFFFF)))


KEY_MIN = -2147483647


class RouteQuant:
    """grid = ceil(T/TPB) CTAs x 256 threads. Quantises TPB hidden rows to MXFP4 (plain row-major),
    zeroes their fp32 accumulation rows, routes each token with one warp (DeepSeek-V3 or
    precomputed) and assigns per-expert slots with atomics. TPB == 1: warp 0 routes while warps
    1-7 quantise; TPB > 1: every warp routes its token, then all threads quantise."""

    def __init__(self, E, K, H, EL, mode, tpb, do_quant=True):
        self.E, self.K, self.H, self.EL, self.mode, self.tpb = E, K, H, EL, mode, tpb
        self.do_quant = do_quant
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        bias: cute.Tensor,
        ids_in: cute.Tensor,
        w_in: cute.Tensor,
        hidden: cute.Tensor,
        xq: cute.Tensor,
        xs: cute.Tensor,
        tok_e: cute.Tensor,
        tok_slot: cute.Tensor,
        tok_w: cute.Tensor,
        counts: cute.Tensor,
        accbuf: cute.Tensor,
        offset: Int32,
        n_group: Int32,
        topk_group: Int32,
        rsf: Float32,
        stream,
    ):
        T = hidden.shape[0]
        E = self.E

        @cute.struct
        class Smem:
            sb: cute.struct.MemRange[Float32, self.tpb * E]
            gs: cute.struct.MemRange[Float32, self.tpb * E]

        self.smem_t = Smem
        self.kernel(
            logits,
            bias,
            ids_in,
            w_in,
            hidden,
            xq,
            xs,
            tok_e,
            tok_slot,
            tok_w,
            counts,
            accbuf,
            offset,
            n_group,
            topk_group,
            rsf,
        ).launch(
            grid=[(T + self.tpb - 1) // self.tpb, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def quant_rows(self, hidden, xq, xs, t0, qi, nq):
        H = self.H
        T = hidden.shape[0]
        G = H // 32
        NG = self.tpb * G
        NJ = (NG + nq - 1) // nq
        hid32 = cute.make_tensor(
            cute.recast_ptr(hidden.iterator, dtype=Int32),
            cute.make_layout((T, G, 16), stride=(H // 2, 16, 1)),
        )
        xq32 = cute.make_tensor(
            cute.recast_ptr(xq.iterator, dtype=Int32),
            cute.make_layout((T, G, 4), stride=(H // 8, 4, 1)),
        )
        hw = cute.make_rmem_tensor((NJ, 16), Int32)
        v = cute.make_rmem_tensor((32,), Float32)
        words = cute.make_rmem_tensor((4,), Int32)
        # issue every load first (indices clamped -> branch free), then convert
        for j in range_constexpr(NJ):
            gl = qi + j * nq
            glc = Int32(cutlass.select_(gl < NG, gl, NG - 1))
            tl = glc // G
            g = glc - tl * G
            t = Int32(cutlass.select_(t0 + tl < T, t0 + tl, T - 1))
            cute.autovec_copy(hid32[t, g, None], hw[j, None])
        for j in range_constexpr(NJ):
            gl = qi + j * nq
            tl = gl // G
            g = gl - tl * G
            t = t0 + tl
            if gl < NG and t < T:
                for i in range_constexpr(16):
                    wv = hw[j, i]
                    v[2 * i] = bits_f32(wv << 16)
                    v[2 * i + 1] = bits_f32(wv & Int32(-65536))
                b = quant32(v, words)
                cute.autovec_copy(words, xq32[t, g, None])
                xs[t, g] = Uint8(b)

    @cute.jit
    def route(
        self,
        t,
        lane,
        logits,
        bias,
        ids_in,
        w_in,
        tok_e,
        tok_slot,
        tok_w,
        counts,
        s_sb,
        s_gs,
        offset,
        n_group,
        topk_group,
        rsf,
    ):
        E, K, EL = self.E, self.K, self.EL
        NE = (E + 31) // 32
        my_id = Int32(-1)
        my_w = Float32(0.0)
        if const_expr(self.mode == 0):
            keys = cute.make_rmem_tensor((NE,), Int32)
            sv = cute.make_rmem_tensor((NE,), Float32)
            for j in range_constexpr(NE):
                e = j * 32 + lane
                ec = Int32(cutlass.select_(e < E, e, E - 1))
                x = Float32(logits[t, ec])
                s = Float32(0.5) + Float32(0.5) * tanh_approx(Float32(0.5) * x)
                sb = s + Float32(bias[ec])
                sv[j] = s
                keys[j] = Int32(cutlass.select_(e < E, fkey(sb), Int32(KEY_MIN)))
            if n_group > 1:
                for j in range_constexpr(NE):
                    e = j * 32 + lane
                    if e < E:
                        s_sb[e] = sv[j] + Float32(bias[e])
                cute.arch.sync_warp()
                Gs = E // n_group
                for g in range(lane, n_group, 32):
                    m1 = Float32(-3.0e38)
                    m2 = Float32(-3.0e38)
                    for jj in range(Gs):
                        x = s_sb[g * Gs + jj]
                        nm2 = Float32(
                            cutlass.select_(x > m1, m1, cute.arch.fmax(m2, x))
                        )
                        m1 = cute.arch.fmax(m1, x)
                        m2 = nm2
                    s_gs[g] = m1 + m2
                cute.arch.sync_warp()
                for r in range(topk_group):  # noqa: B007
                    bv = Float32(-3.4e38)
                    bi = Int32(1 << 30)
                    for g in range(lane, n_group, 32):
                        x = s_gs[g]
                        take = x > bv
                        bv = Float32(cutlass.select_(take, x, bv))
                        bi = Int32(cutlass.select_(take, g, bi))
                    bv, bi = warp_argmax(bv, bi)
                    cute.arch.sync_warp()
                    if lane == 0:
                        s_gs[bi] = Float32(-3.4e38)  # selected group marker
                    cute.arch.sync_warp()
                for j in range_constexpr(NE):
                    e = j * 32 + lane
                    if e < E:
                        if s_gs[e // Gs] > Float32(-3.3e38):
                            keys[j] = Int32(KEY_MIN)
            ssum = Float32(0.0)
            for k in range(K):
                lb = keys[0]
                lj = Int32(0)
                for j in range_constexpr(1, NE):
                    take = keys[j] > lb
                    lb = Int32(cutlass.select_(take, keys[j], lb))
                    lj = Int32(cutlass.select_(take, Int32(j), lj))
                m = cute.arch.warp_redux_sync(lb, "max")
                cand = Int32(cutlass.select_(lb == m, lj * 32 + lane, Int32(1 << 30)))
                win = cute.arch.warp_redux_sync(cand, "min")
                wj = win // 32
                wl = win - wj * 32
                mys = sv[0]
                for j in range_constexpr(1, NE):
                    mys = Float32(cutlass.select_(wj == j, sv[j], mys))
                s_win = cute.arch.shuffle_sync(mys, wl)
                for j in range_constexpr(NE):
                    keys[j] = Int32(
                        cutlass.select_(
                            (wj == j) & (lane == wl), Int32(KEY_MIN), keys[j]
                        )
                    )
                ssum = ssum + s_win
                if lane == k:
                    my_id = win
                    my_w = s_win
            my_w = my_w / (ssum + Float32(1e-20)) * rsf
        else:
            if lane < K:
                my_id = Int32(ids_in[t, lane])
                my_w = Float32(w_in[t, lane])
            # One assignment per (token, expert): this pipeline holds at most one row per
            # token and expert, so a token that names an expert more than once keeps the
            # first of those slots with their summed weight and the others go unrouted.
            w_sum = Float32(0.0)
            first = Int32(1)
            for j in range_constexpr(K):
                same = cute.arch.shuffle_sync(my_id, j) == my_id
                w_j = cute.arch.shuffle_sync(my_w, j)
                w_sum = w_sum + Float32(cutlass.select_(same, w_j, Float32(0.0)))
                first = Int32(cutlass.select_(same & (lane > j), Int32(0), first))
            my_id = Int32(cutlass.select_(first != 0, my_id, Int32(-1)))
            my_w = Float32(cutlass.select_(first != 0, w_sum, Float32(0.0)))
        if lane < K:
            loc = my_id - offset
            i = t * K + lane
            if loc >= 0 and loc < EL:
                slot = cute.arch.atomic_add(
                    counts.iterator + loc, Int32(1), scope="gpu"
                )
                tok_e[i] = loc
                tok_slot[i] = slot
                tok_w[i] = my_w
            else:
                tok_e[i] = Int32(-1)
                tok_slot[i] = Int32(0)
                tok_w[i] = Float32(0.0)

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,
        bias: cute.Tensor,
        ids_in: cute.Tensor,
        w_in: cute.Tensor,
        hidden: cute.Tensor,
        xq: cute.Tensor,
        xs: cute.Tensor,
        tok_e: cute.Tensor,
        tok_slot: cute.Tensor,
        tok_w: cute.Tensor,
        counts: cute.Tensor,
        accbuf: cute.Tensor,
        offset: Int32,
        n_group: Int32,
        topk_group: Int32,
        rsf: Float32,
    ):
        E, H = self.E, self.H
        NT = self.threads
        TPB = self.tpb
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        T = hidden.shape[0]
        t0 = bidx * TPB
        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(self.smem_t)
        s_sb = cute.make_tensor(st.sb.data_ptr() + warp * E, cute.make_layout(E))
        s_gs = cute.make_tensor(st.gs.data_ptr() + warp * E, cute.make_layout(E))
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        if const_expr(TPB == 1):
            if warp == 0:
                self.route(
                    t0,
                    lane,
                    logits,
                    bias,
                    ids_in,
                    w_in,
                    tok_e,
                    tok_slot,
                    tok_w,
                    counts,
                    s_sb,
                    s_gs,
                    offset,
                    n_group,
                    topk_group,
                    rsf,
                )
            else:
                if const_expr(self.do_quant):
                    self.quant_rows(hidden, xq, xs, t0, tidx - 32, NT - 32)
        else:
            if warp < TPB and t0 + warp < T:
                self.route(
                    t0 + warp,
                    lane,
                    logits,
                    bias,
                    ids_in,
                    w_in,
                    tok_e,
                    tok_slot,
                    tok_w,
                    counts,
                    s_sb,
                    s_gs,
                    offset,
                    n_group,
                    topk_group,
                    rsf,
                )
            if const_expr(self.do_quant):
                self.quant_rows(hidden, xq, xs, t0, tidx, NT)

        # ---- zero the fp32 accumulation rows ----
        acc4 = cute.make_tensor(
            accbuf.iterator, cute.make_layout((T, H // 4, 4), stride=(H, 4, 1))
        )
        z4 = cute.make_rmem_tensor((4,), Float32)
        for i in range_constexpr(4):
            z4[i] = Float32(0.0)
        NZ = TPB * (H // 4)
        for j in range_constexpr((NZ + NT - 1) // NT):
            zl = tidx + j * NT
            tl = zl // (H // 4)
            c = zl - tl * (H // 4)
            t = t0 + tl
            if zl < NZ and t < T:
                cute.autovec_copy(z4, acc4[t, c, None])


class Scatter:
    """(fuse_quant: xq is the bf16 hidden tensor and the row is quantised here.) Every CTA first scans the per-expert counts (rows padded to 128); CTA 0 publishes
    row_start / cnt / tile_expert / meta[0] = #m-tiles for the GEMMs. Then one warp per token
    loads the token's quantised row + scales once and writes them into each of its expert-sorted
    padded slots (A operand of GEMM1; scales in the tcgen05 block-scaled SF layout)."""

    def __init__(self, K, H, EL, fuse_quant=False):
        self.K, self.H, self.EL = K, H, EL
        self.fuse_quant = fuse_quant
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        xq: cute.Tensor,
        xs: cute.Tensor,
        tok_e: cute.Tensor,
        tok_slot: cute.Tensor,
        tok_w: cute.Tensor,
        counts: cute.Tensor,
        row_start: cute.Tensor,
        cnt: cute.Tensor,
        tile_expert: cute.Tensor,
        meta: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
        perm_tok: cute.Tensor,
        perm_w: cute.Tensor,
        stream,
    ):
        T = xq.shape[0]
        wpb = self.threads // 32

        @cute.struct
        class Smem:
            rs: cute.struct.MemRange[Int32, self.EL]
            wsum: cute.struct.MemRange[Int32, 32]
            misc: cute.struct.MemRange[Int32, 4]

        self.smem_t = Smem
        self.kernel(
            xq,
            xs,
            tok_e,
            tok_slot,
            tok_w,
            counts,
            row_start,
            cnt,
            tile_expert,
            meta,
            a1,
            sfa1,
            perm_tok,
            perm_w,
        ).launch(
            grid=[(T + wpb - 1) // wpb, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        xq: cute.Tensor,
        xs: cute.Tensor,
        tok_e: cute.Tensor,
        tok_slot: cute.Tensor,
        tok_w: cute.Tensor,
        counts: cute.Tensor,
        row_start: cute.Tensor,
        cnt: cute.Tensor,
        tile_expert: cute.Tensor,
        meta: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
        perm_tok: cute.Tensor,
        perm_w: cute.Tensor,
    ):
        K, H, EL = self.K, self.H, self.EL
        NT = self.threads
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(self.smem_t)
        rs_s = st.rs.get_tensor(cute.make_layout(EL))
        wsum = st.wsum.get_tensor(cute.make_layout(32))
        misc = st.misc.get_tensor(cute.make_layout(4))
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        T = xq.shape[0]
        t = bidx * (NT // 32) + warp
        tc = Int32(cutlass.select_(t < T, t, T - 1))
        # prefetch this warp's token: assignments, packed row, scale words
        e_k = Int32(-1)
        s_k = Int32(0)
        w_k = Float32(0.0)
        if lane < K:
            e_k = Int32(tok_e[tc * K + lane])
            s_k = Int32(tok_slot[tc * K + lane])
            w_k = Float32(tok_w[tc * K + lane])
        G = H // 32  # 16B chunks per packed row (= 32-element quant groups)
        dst = cute.make_tensor(
            cute.recast_ptr(a1.iterator, dtype=Int32),
            cute.make_layout((a1.shape[0], G, 4), stride=(H // 8, 4, 1)),
        )
        NJ = (G + 31) // 32
        buf = cute.make_rmem_tensor((NJ, 4), Int32)
        KS = H // 32
        KW = KS // 4  # scale words per row
        NW = (KW + 31) // 32
        sbuf = cute.make_rmem_tensor((NW,), Int32)
        if const_expr(self.fuse_quant):
            hid32 = cute.make_tensor(
                cute.recast_ptr(xq.iterator, dtype=Int32),
                cute.make_layout((T, G, 16), stride=(H // 2, 16, 1)),
            )
            hw = cute.make_rmem_tensor((NJ, 16), Int32)
            v = cute.make_rmem_tensor((32,), Float32)
            words = cute.make_rmem_tensor((4,), Int32)
            sb = cute.make_rmem_tensor((NJ,), Int32)
            for j in range_constexpr(NJ):
                c = lane + j * 32
                cc = Int32(cutlass.select_(c < G, c, G - 1))
                cute.autovec_copy(hid32[tc, cc, None], hw[j, None])
            for j in range_constexpr(NJ):
                for i in range_constexpr(16):
                    wv = hw[j, i]
                    v[2 * i] = bits_f32(wv << 16)
                    v[2 * i + 1] = bits_f32(wv & Int32(-65536))
                sb[j] = quant32(v, words)
                for i in range_constexpr(4):
                    buf[j, i] = words[i]
            # scale word w = (lane + 32 j) // 4 assembled from 4 neighbouring lanes, owned by lane % 4 == 0
            base4 = lane - lane % 4
            for j in range_constexpr(NJ):
                b0 = cute.arch.shuffle_sync(sb[j], base4)
                b1 = cute.arch.shuffle_sync(sb[j], base4 + 1)
                b2 = cute.arch.shuffle_sync(sb[j], base4 + 2)
                b3 = cute.arch.shuffle_sync(sb[j], base4 + 3)
                hw[j, 0] = (
                    (b0 & 0xFF)
                    | ((b1 & 0xFF) << 8)
                    | ((b2 & 0xFF) << 16)
                    | ((b3 & 0xFF) << 24)
                )
        else:
            src = cute.make_tensor(
                cute.recast_ptr(xq.iterator, dtype=Int32),
                cute.make_layout((T, G, 4), stride=(H // 8, 4, 1)),
            )
            for j in range_constexpr(NJ):
                c = lane + j * 32
                cc = Int32(cutlass.select_(c < G, c, G - 1))
                cute.autovec_copy(src[tc, cc, None], buf[j, None])
            srcs = cute.make_tensor(
                cute.recast_ptr(xs.iterator, dtype=Int32),
                cute.make_layout((T, KW), stride=(KW, 1)),
            )
            for j in range_constexpr(NW):
                c = lane + j * 32
                cc = Int32(cutlass.select_(c < KW, c, KW - 1))
                sbuf[j] = srcs[tc, cc]

        # ---- expert scan (every CTA; CTA 0 publishes) ----
        if tidx == 0:
            misc[0] = Int32(0)
        cute.arch.sync_threads()
        for c in range_constexpr((EL + NT - 1) // NT):
            ee = c * NT + tidx
            cn = Int32(0)
            if ee < EL:
                cn = Int32(counts[ee])
            tiles = (cn + BM - 1) // BM
            x = tiles
            for off in (1, 2, 4, 8, 16):
                y = cute.arch.shuffle_sync_up(x, offset=off)
                if lane >= off:
                    x = x + y
            if lane == 31:
                wsum[warp] = x
            cute.arch.sync_threads()
            if warp == 0:
                ws = Int32(0)
                if lane < NT // 32:
                    ws = wsum[lane]
                for off in (1, 2, 4, 8, 16):
                    y = cute.arch.shuffle_sync_up(ws, offset=off)
                    if lane >= off:
                        ws = ws + y
                if lane < NT // 32:
                    wsum[lane] = ws
            cute.arch.sync_threads()
            base = misc[0]
            wprefix = Int32(0)
            if warp > 0:
                wprefix = wsum[warp - 1]
            excl = base + wprefix + x - tiles
            if ee < EL:
                rs_s[ee] = excl * BM
                if bidx == 0:
                    row_start[ee] = excl * BM
                    cnt[ee] = cn
                    for jj in range(tiles):
                        # expert | valid rows of this m-tile << 16
                        vrj = cn - jj * BM
                        if vrj > BM:
                            vrj = Int32(BM)
                        tile_expert[excl + jj] = ee | (vrj << 16)
            cute.arch.sync_threads()
            if tidx == NT - 1:
                misc[0] = base + wsum[NT // 32 - 1]
            cute.arch.sync_threads()
        if bidx == 0 and tidx == 0:
            meta[0] = misc[0]

        # ---- scatter the token's row to each of its local expert slots ----
        if t < T:
            pk = Int32(-1)
            if e_k >= 0:
                pk = rs_s[e_k] + s_k
            if lane < K and e_k >= 0:
                perm_tok[pk] = t
                perm_w[pk] = w_k
            dview = cute.make_tensor(
                cute.recast_ptr(sfa1.iterator, dtype=Int32),
                cute.make_layout((sfa1.shape[0] // 4,), stride=(1,)),
            )
            for k in range(K):
                p = cute.arch.shuffle_sync(pk, k)
                if p >= 0:
                    for j in range_constexpr(NJ):
                        c = lane + j * 32
                        if c < G:
                            cute.autovec_copy(buf[j, None], dst[p, c, None])
                    # SF word offset for (row p, sf col group jw): (p//128)*(KS*32) + jw*128
                    #   + (p%32)*4 + (p%128)//32
                    rb = (p // 128) * (KS * 32) + (p % 32) * 4 + ((p % 128) // 32)
                    if const_expr(self.fuse_quant):
                        for j in range_constexpr(NJ):
                            g4 = lane + j * 32
                            if lane % 4 == 0 and g4 < G:
                                dview[rb + (g4 // 4) * 128] = hw[j, 0]
                    else:
                        for j in range_constexpr(NW):
                            c = lane + j * 32
                            if c < KW:
                                dview[rb + c * 128] = sbuf[j]


class ScatterA:
    """Every CTA first scans the per-expert counts (rows padded to 128); CTA 0 publishes
    row_start / cnt / tile_expert / meta[0] = #m-tiles for the GEMMs. Then one warp per (token, k)
    assignment copies the quantised token row into its expert-sorted padded slot (A operand of
    GEMM1) and its scales into the tcgen05 block-scaled SF layout."""

    def __init__(self, K, H, EL):
        self.K, self.H, self.EL = K, H, EL
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        xq: cute.Tensor,
        xs: cute.Tensor,
        tok_e: cute.Tensor,
        tok_slot: cute.Tensor,
        tok_w: cute.Tensor,
        counts: cute.Tensor,
        row_start: cute.Tensor,
        cnt: cute.Tensor,
        tile_expert: cute.Tensor,
        meta: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
        perm_tok: cute.Tensor,
        perm_w: cute.Tensor,
        stream,
    ):
        n = tok_e.shape[0]
        wpb = self.threads // 32

        @cute.struct
        class Smem:
            rs: cute.struct.MemRange[Int32, self.EL]
            wsum: cute.struct.MemRange[Int32, 32]
            misc: cute.struct.MemRange[Int32, 4]

        self.smem_t = Smem
        self.kernel(
            xq,
            xs,
            tok_e,
            tok_slot,
            tok_w,
            counts,
            row_start,
            cnt,
            tile_expert,
            meta,
            a1,
            sfa1,
            perm_tok,
            perm_w,
        ).launch(
            grid=[(n + wpb - 1) // wpb, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        xq: cute.Tensor,
        xs: cute.Tensor,
        tok_e: cute.Tensor,
        tok_slot: cute.Tensor,
        tok_w: cute.Tensor,
        counts: cute.Tensor,
        row_start: cute.Tensor,
        cnt: cute.Tensor,
        tile_expert: cute.Tensor,
        meta: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
        perm_tok: cute.Tensor,
        perm_w: cute.Tensor,
    ):
        K, H, EL = self.K, self.H, self.EL
        NT = self.threads
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(self.smem_t)
        rs_s = st.rs.get_tensor(cute.make_layout(EL))
        wsum = st.wsum.get_tensor(cute.make_layout(32))
        misc = st.misc.get_tensor(cute.make_layout(4))
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        i = bidx * (NT // 32) + warp
        n = tok_e.shape[0]
        # prefetch this warp's assignment
        ic = Int32(cutlass.select_(i < n, i, n - 1))
        e = Int32(tok_e[ic])
        slot = Int32(tok_slot[ic])
        wgt = Float32(tok_w[ic])

        # ---- expert scan (every CTA; CTA 0 publishes) ----
        if tidx == 0:
            misc[0] = Int32(0)
        cute.arch.sync_threads()
        for c in range_constexpr((EL + NT - 1) // NT):
            ee = c * NT + tidx
            cn = Int32(0)
            if ee < EL:
                cn = Int32(counts[ee])
            tiles = (cn + BM - 1) // BM
            x = tiles
            for off in (1, 2, 4, 8, 16):
                y = cute.arch.shuffle_sync_up(x, offset=off)
                if lane >= off:
                    x = x + y
            if lane == 31:
                wsum[warp] = x
            cute.arch.sync_threads()
            if warp == 0:
                ws = Int32(0)
                if lane < NT // 32:
                    ws = wsum[lane]
                for off in (1, 2, 4, 8, 16):
                    y = cute.arch.shuffle_sync_up(ws, offset=off)
                    if lane >= off:
                        ws = ws + y
                if lane < NT // 32:
                    wsum[lane] = ws
            cute.arch.sync_threads()
            base = misc[0]
            wprefix = Int32(0)
            if warp > 0:
                wprefix = wsum[warp - 1]
            excl = base + wprefix + x - tiles
            if ee < EL:
                rs_s[ee] = excl * BM
                if bidx == 0:
                    row_start[ee] = excl * BM
                    cnt[ee] = cn
                    for j in range(tiles):
                        # expert | valid rows of this m-tile << 16
                        vrj = cn - j * BM
                        if vrj > BM:
                            vrj = Int32(BM)
                        tile_expert[excl + j] = ee | (vrj << 16)
            cute.arch.sync_threads()
            if tidx == NT - 1:
                misc[0] = base + wsum[NT // 32 - 1]
            cute.arch.sync_threads()
        if bidx == 0 and tidx == 0:
            meta[0] = misc[0]

        # ---- scatter ----
        if i < n and e >= 0:
            t = i // K
            p = rs_s[e] + slot
            if lane == 0:
                perm_tok[p] = t
                perm_w[p] = wgt
            G = H // 32  # 16B chunks per packed row
            src = cute.make_tensor(
                cute.recast_ptr(xq.iterator, dtype=Int32),
                cute.make_layout((xq.shape[0], G, 4), stride=(H // 8, 4, 1)),
            )
            dst = cute.make_tensor(
                cute.recast_ptr(a1.iterator, dtype=Int32),
                cute.make_layout((a1.shape[0], G, 4), stride=(H // 8, 4, 1)),
            )
            NJ = (G + 31) // 32
            buf = cute.make_rmem_tensor((NJ, 4), Int32)
            for j in range_constexpr(NJ):
                c = lane + j * 32
                cc = Int32(cutlass.select_(c < G, c, G - 1))
                cute.autovec_copy(src[t, cc, None], buf[j, None])
            for j in range_constexpr(NJ):
                c = lane + j * 32
                if c < G:
                    cute.autovec_copy(buf[j, None], dst[p, c, None])
            # scales: SF layout word offset for (row p, sf col group j=kk//4):
            # (p//128)*(KS*32) + j*128 + (p%32)*4 + (p%128)//32,  KS = H//32
            KS = H // 32
            srcs = cute.make_tensor(
                cute.recast_ptr(xs.iterator, dtype=Int32),
                cute.make_layout((xs.shape[0], KS // 4), stride=(KS // 4, 1)),
            )
            dview = cute.make_tensor(
                cute.recast_ptr(sfa1.iterator, dtype=Int32),
                cute.make_layout((sfa1.shape[0] // 4,), stride=(1,)),
            )
            rb = (p // 128) * (KS * 32) + (p % 32) * 4 + ((p % 128) // 32)
            for j in range(lane, KS // 4, 32):
                dview[rb + j * 128] = srcs[t, j]


class Finalize:
    """fp32 accumulation buffer -> bf16 output, 8 elements per thread; resets the expert counters
    for the next call."""

    def __init__(self, H, EL):
        self.H = H
        self.EL = EL
        self.threads = 256

    @cute.jit
    def __call__(
        self, accbuf: cute.Tensor, out: cute.Tensor, counts: cute.Tensor, stream
    ):
        T = out.shape[0]
        n8 = T * (self.H // 8)
        self.kernel(accbuf, out, counts).launch(
            grid=[(n8 + self.threads - 1) // self.threads, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, accbuf: cute.Tensor, out: cute.Tensor, counts: cute.Tensor):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        T = out.shape[0]
        H8 = self.H // 8
        if bidx == 0:
            for e in range(tidx, self.EL, self.threads):
                counts[e] = Int32(0)
        i = bidx * self.threads + tidx
        if i < T * H8:
            a8 = cute.make_tensor(
                accbuf.iterator, cute.make_layout((T * H8, 8), stride=(8, 1))
            )
            o8 = cute.make_tensor(
                out.iterator, cute.make_layout((T * H8, 8), stride=(8, 1))
            )
            r = cute.make_rmem_tensor((8,), Float32)
            cute.autovec_copy(a8[i, None], r)
            ob = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            ob.store(r.load().to(cutlass.BFloat16))
            cute.autovec_copy(ob, o8[i, None])


# ---------------------------------------------------------------------------------------------
# Grouped block-scaled GEMM
# ---------------------------------------------------------------------------------------------
"""Grouped MXFP4 x MXFP4 block-scaled GEMM (tcgen05, 1-CTA M=128) over expert-sorted padded rows.

Persistent, warp specialised (structure follows the CUTLASS CuTe DSL dense block-scaled example):
  warps 0-3: epilogue (TMEM -> registers -> fused epilogue -> global)
  warp 4   : MMA issue (tcgen05.mma.block_scale, SF smem -> tmem copies)
  warp 5   : TMA producer (A, B, SFA, SFB)
Work tile = (m_tile of 128 expert-sorted rows, n_tile of BN output columns); m_tile -> expert from
tile_expert[], number of valid m tiles from meta[0].
mode 1 (GEMM1): out cols [up(BN/2) | gate(BN/2)] -> silu(gate)*up -> MXFP4 quant -> A2 + SFA2.
mode 2 (GEMM2): out row p scaled by perm_w[p], fp32 atomically added into accbuf[perm_tok[p], :].
"""

import cutlass.cute as cute
from cutlass import Int32, Float32
from cutlass.cute.nvgpu import cpasync, tcgen05, OperandMajorMode
import cutlass.utils as utils
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils


class MoEGemm:
    def __init__(
        self,
        mode: int,
        N: int,
        K: int,
        num_ctas: int,
        bn: int = 128,
        box_rows: int = 128,
        use_atomics: bool = False,
        epi_groups: int = 2,
        run_len: int = 1,
        b_tiled: bool = False,
        multi_box: bool = False,
        w_evict_first: bool = False,
    ):
        self.mode = mode
        self.N = N  # output columns (2I for GEMM1, H for GEMM2)
        self.K = K  # reduction (H for GEMM1, I for GEMM2)
        self.num_ctas = num_ctas
        self.acc_dtype = Float32
        self.sf_vec_size = 32
        self.cta_group = tcgen05.CtaGroup.ONE
        self.bm = 128
        self.bn = bn
        self.box_rows = box_rows  # rows of A loaded per TMA box
        self.multi_box = (
            multi_box  # load ceil(valid rows / box_rows) boxes per tile (T > box_rows)
        )
        self.w_evict_first = w_evict_first
        self.use_atomics = use_atomics
        self.run_len = run_len  # consecutive n-tiles of one m-tile per scheduling unit
        self.b_tiled = b_tiled
        self.epi_n = 32
        self.eg = (
            epi_groups  # epilogue warp groups (each takes 1/eg of the tile columns)
        )
        self.epilog_warp_id = tuple(range(4 * self.eg))
        self.mma_warp_id = 4 * self.eg
        self.tma_warp_id = 4 * self.eg + 1
        self.threads_per_cta = 32 * (4 * self.eg + 2)
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=128 * self.eg
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=32 * (4 * self.eg + 1)
        )
        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        self.num_tmem_alloc_cols = 512
        self.a_dtype = cutlass.Float4E2M1FN
        self.b_dtype = cutlass.Float4E2M1FN
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.a_major_mode = OperandMajorMode.K
        self.b_major_mode = OperandMajorMode.K

    def _setup_attributes(self):
        self.mma_inst_shape_mn = (self.bm, self.bn)
        self.mma_inst_shape_mn_sfb = (self.bm, cute.round_up(self.bn, 128))
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mn,
        )
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.mma_tiler = (self.bm, self.bn, mma_inst_shape_k * mma_inst_tile_k)
        self.mma_tiler_sfb = (
            self.bm,
            self.mma_inst_shape_mn_sfb[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk = self.mma_tiler
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        self.epi_tile = (self.bm, self.epi_n)
        self.num_acc_stage = 2
        # stage count
        a1 = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
        b1 = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
        sfa1 = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        sfb1 = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        per_stage = (
            cute.size_in_bytes(self.a_dtype, a1)
            + cute.size_in_bytes(self.b_dtype, b1)
            + cute.size_in_bytes(self.sf_dtype, sfa1)
            + cute.size_in_bytes(self.sf_dtype, sfb1)
        )
        self.epi_row_floats = self.bn + 4
        self.epi_buf_bytes = (
            128 * self.epi_row_floats * 4
            if (self.mode == 2 and not self.use_atomics)
            else 0
        )
        self.num_ab_stage = min(
            8, (self.smem_capacity - 2048 - self.epi_buf_bytes) // per_stage
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_ab_stage
        )
        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (self.bm // sf_atom_mn) * mma_inst_tile_k
        self.num_sfb_tmem_cols = (
            self.mma_inst_shape_mn_sfb[1] // sf_atom_mn
        ) * mma_inst_tile_k
        self.num_accumulator_tmem_cols = self.bn * self.num_acc_stage

    @cute.jit
    def __call__(
        self,
        a_u8: cute.Tensor,
        sfa_u8: cute.Tensor,
        b_u8: cute.Tensor,
        sfb_u8: cute.Tensor,
        tile_expert: cute.Tensor,
        meta: cute.Tensor,
        out_q: cute.Tensor,
        out_sf: cute.Tensor,
        perm_tok: cute.Tensor,
        perm_w: cute.Tensor,
        accbuf: cute.Tensor,
        row_start: cute.Tensor,
        cnt: cute.Tensor,
        n_chunk: Int32,
        stream,
    ):
        """a_u8: (rows, K/2) uint8; b_u8: (L, N, K/2) uint8; sf tensors: flat uint8 (already in the
        block-scaled atom layout). out_q/out_sf: GEMM1 outputs; perm_tok/perm_w/accbuf: GEMM2."""
        self._setup_attributes()
        rows = a_u8.shape[0]
        L = b_u8.shape[0]
        N, K = self.N, self.K
        a_layout = cute.make_ordered_layout((rows, K, 1), order=(1, 0, 2))
        b_layout = cute.make_ordered_layout((N, K, L), order=(1, 0, 2))
        if const_expr(self.b_tiled):
            # weights stored k-step-major, [L][K/256][N][128 B] (the blocked order every pipeline
            # reads); every (128-row, 256-element) TMA box is one contiguous 16 KB block
            assert self.bn == 128, "the blocked weight prefetch assumes 128-row N tiles"
            b_layout = cute.make_layout(
                ((128, N // 128), (256, K // 256), L),
                stride=((256, 128 * 256), (1, N * 256), N * K),
            )
        a_tensor = cute.make_tensor(
            cute.recast_ptr(a_u8.iterator, dtype=self.a_dtype), a_layout
        )
        b_tensor = cute.make_tensor(
            cute.recast_ptr(b_u8.iterator, dtype=self.b_dtype), b_layout
        )
        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(
            a_tensor.shape, self.sf_vec_size
        )
        sfa_tensor = cute.make_tensor(
            cute.recast_ptr(sfa_u8.iterator, dtype=self.sf_dtype), sfa_layout
        )
        sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(
            (N, K, L), self.sf_vec_size
        )
        sfb_tensor = cute.make_tensor(
            cute.recast_ptr(sfb_u8.iterator, dtype=self.sf_dtype), sfb_layout
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mn,
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mn_sfb,
        )

        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        if const_expr(self.box_rows < self.bm):
            # plain 2D TMA of only the first box_rows rows of the (K-major, SW128) A stage
            a_raw_layout = cute.make_composed_layout(
                cute.make_swizzle(3, 4, 3),
                0,
                cute.make_layout(
                    (self.box_rows, self.mma_tiler[2]), stride=(self.mma_tiler[2], 1)
                ),
            )
            tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                a_tensor[(None, None, 0)],
                a_raw_layout,
                (self.box_rows, self.mma_tiler[2]),
            )
        else:
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                a_tensor,
                a_smem_layout,
                self.mma_tiler,
                tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b_tensor,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        sfa_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
        sfa_smem_layout = cute.slice_(
            self.sfa_smem_layout_staged, (None, None, None, 0)
        )
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            sfa_op,
            sfa_tensor,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB((1, 1), tiled_mma.thr_id)
        sfb_smem_layout = cute.slice_(
            self.sfb_smem_layout_staged, (None, None, None, 0)
        )
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb_tensor,
            sfb_smem_layout,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        a_copy_size = (
            cute.size_in_bytes(self.a_dtype, a_smem_layout) * self.box_rows // self.bm
        )
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        sfa_copy_size = cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        sfb_copy_size = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.num_tma_load_bytes = (
            a_copy_size + b_copy_size + sfa_copy_size + sfb_copy_size
        )
        self.a_box_bytes = a_copy_size
        if const_expr(self.box_rows < self.bm and self.multi_box):
            # A boxes (only the valid rows of each tile) are added per stage via expect_tx
            self.num_tma_load_bytes = b_copy_size + sfa_copy_size + sfb_copy_size
        self.tx_no_a = b_copy_size + sfb_copy_size

        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sEpi: cute.struct.Align[
                cute.struct.MemRange[Float32, max(4, self.epi_buf_bytes // 4)], 128
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            tile_expert,
            meta,
            out_q,
            out_sf,
            perm_tok,
            perm_w,
            accbuf,
            row_start,
            cnt,
            n_chunk,
        ).launch(
            grid=[self.num_ctas, 1, 1],
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        tile_expert: cute.Tensor,
        meta: cute.Tensor,
        out_q: cute.Tensor,
        out_sf: cute.Tensor,
        perm_tok: cute.Tensor,
        perm_w: cute.Tensor,
        accbuf: cute.Tensor,
        row_start: cute.Tensor,
        cnt: cute.Tensor,
        n_chunk: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)

        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )

        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 128 * self.eg
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=False,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        if const_expr(self.box_rows == self.bm):
            gA_mkl = cute.local_tile(
                mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gSFB_nkl = cute.local_tile(
            mSFB_nkl,
            cute.slice_(self.mma_tiler_sfb, (0, None, None)),
            (None, None, None),
        )
        k_tile_cnt = (self.K + self.mma_tiler[2] - 1) // self.mma_tiler[2]

        thr_mma = tiled_mma.get_slice(0)
        thr_mma_sfb = tiled_mma_sfb.get_slice(0)
        if const_expr(self.box_rows == self.bm):
            tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)

        one_cta = cute.make_layout(1)
        if const_expr(self.box_rows < self.bm):
            BK = self.mma_tiler[2]
            # (box rows, K, sub-box, stage): sub-box c holds tile rows [c*box_rows, (c+1)*box_rows)
            sA_raw = storage.sA.get_tensor(
                cute.make_layout(
                    (self.box_rows, BK, self.bm // self.box_rows, self.num_ab_stage),
                    stride=(BK, 1, self.box_rows * BK, self.bm * BK),
                ),
                swizzle=cute.make_swizzle(3, 4, 3),
            )
            gA_raw = cute.local_tile(mA_mkl, (self.box_rows, BK), (None, None))
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                one_cta,
                cute.group_modes(sA_raw, 0, 2),
                cute.group_modes(gA_raw, 0, 2),
            )
        else:
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                one_cta,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            one_cta,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa,
            0,
            one_cta,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb,
            0,
            one_cta,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, self.num_acc_stage)
        )

        pipeline_init_wait(cluster_shape_mn=(1, 1))
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        n_tiles_n = self.N // self.bn
        num_mt = meta[0]
        total_tiles = num_mt * n_tiles_n
        R = self.run_len
        total_runs = total_tiles // R  # noqa: F841
        grid_n = cute.arch.grid_dim()[0]

        # TMEM allocation + retrieve barrier at one call site for epilogue + MMA warps
        if warp_idx < self.tma_warp_id:
            if warp_idx == self.epilog_warp_id[0]:
                tmem.allocate(self.num_tmem_alloc_cols)
            cute.arch.sync_warp()
            tmem.wait_for_alloc()

        # ---------------- TMA producer warp ----------------
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            tile = bidx
            while tile < total_tiles:
                mt, nt = self.tile_coord(tile, num_mt, n_chunk)
                info = tile_expert[mt]
                ex = info & 0xFFFF
                n_sub = Int32(1)
                if const_expr(self.box_rows < self.bm and self.multi_box):
                    vr = info >> 16
                    if vr < 1:
                        vr = Int32(1)
                    n_sub = (vr + self.box_rows - 1) // self.box_rows
                    tAgA_slice = tAgA[(None, mt * (self.bm // self.box_rows), None)]
                elif const_expr(self.box_rows < self.bm):
                    tAgA_slice = tAgA[(None, mt * (self.bm // self.box_rows), None)]
                else:
                    tAgA_slice = tAgA[(None, mt, None, 0)]
                tBgB_slice = tBgB[(None, nt, None, ex)]
                tAgSFA_slice = tAgSFA[(None, mt, None, 0)]
                tBgSFB_slice = tBgSFB[(None, nt, None, ex)]
                ab_producer_state.reset_count()
                peek_ab_empty_status = cutlass.Boolean(1)
                if ab_producer_state.count < k_tile_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                        ab_producer_state
                    )
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):  # noqa: B007
                    ab_pipeline.producer_acquire(
                        ab_producer_state, peek_ab_empty_status
                    )
                    bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    if const_expr(self.box_rows < self.bm and self.multi_box):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_expect_tx(bar, n_sub * self.a_box_bytes)
                        for c in cutlass.range(n_sub, unroll=1):
                            cute.copy(
                                tma_atom_a,
                                tAgA[
                                    (
                                        None,
                                        mt * (self.bm // self.box_rows) + c,
                                        ab_producer_state.count,
                                    )
                                ],
                                tAsA[(None, c, ab_producer_state.index)],
                                tma_bar_ptr=bar,
                            )
                    elif const_expr(self.box_rows < self.bm):
                        # T <= box rows: one box always covers every valid row of the tile
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, ab_producer_state.count)],
                            tAsA[(None, 0, ab_producer_state.index)],
                            tma_bar_ptr=bar,
                        )
                    else:
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, ab_producer_state.count)],
                            tAsA[(None, ab_producer_state.index)],
                            tma_bar_ptr=bar,
                        )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, ab_producer_state.count)],
                        tBsB[(None, ab_producer_state.index)],
                        tma_bar_ptr=bar,
                        cache_policy=self.w_policy(),
                    )
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA_slice[(None, ab_producer_state.count)],
                        tAsSFA[(None, ab_producer_state.index)],
                        tma_bar_ptr=bar,
                    )
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB_slice[(None, ab_producer_state.count)],
                        tBsSFB[(None, ab_producer_state.index)],
                        tma_bar_ptr=bar,
                        cache_policy=self.w_policy(),
                    )
                    ab_producer_state.advance()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if ab_producer_state.count < k_tile_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                            ab_producer_state
                        )
                tile += grid_n
            ab_pipeline.producer_tail(ab_producer_state)

        # ---------------- MMA warp ----------------
        if warp_idx == self.mma_warp_id:
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols, dtype=self.sf_dtype
            )
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            tiled_copy_s2t_sfa, tCsSFA_compact_s2t, tCtSFA_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            )
            tiled_copy_s2t_sfb, tCsSFB_compact_s2t, tCtSFB_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)
            )

            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            tile = bidx
            while tile < total_tiles:
                tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                ab_consumer_state.reset_count()
                peek_ab_full_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_tile_cnt:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(
                        ab_consumer_state
                    )
                acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in range(k_tile_cnt):
                    ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)
                    s2t_stage_coord = (None, None, None, None, ab_consumer_state.index)
                    cute.copy(
                        tiled_copy_s2t_sfa,
                        tCsSFA_compact_s2t[s2t_stage_coord],
                        tCtSFA_compact_s2t,
                    )
                    cute.copy(
                        tiled_copy_s2t_sfb,
                        tCsSFB_compact_s2t[s2t_stage_coord],
                        tCtSFB_compact_s2t,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                    tile_crd = (None, None, None, ab_consumer_state.index)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        [tCrA[tile_crd], tCtSFA],
                        [tCrB[tile_crd], tCtSFB],
                        tCtAcc,
                    )
                    ab_pipeline.consumer_release(ab_consumer_state)
                    ab_consumer_state.advance()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if ab_consumer_state.count < k_tile_cnt:
                        peek_ab_full_status = ab_pipeline.consumer_try_wait(
                            ab_consumer_state
                        )
                acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile += grid_n
            acc_pipeline.producer_tail(acc_producer_state)

        # ---------------- epilogue warps ----------------
        if warp_idx < self.mma_warp_id:
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            copy_atom_t2r = sm100_utils.get_tmem_load_op(
                self.cta_tile_shape_mnk,
                utils.LayoutEnum.ROW_MAJOR,
                Float32,
                Float32,
                self.epi_tile,
                False,
            )
            tAcc_epi = cute.flat_divide(
                tCtAcc_base[((None, None), 0, 0, None)], self.epi_tile
            )
            tiled_copy_t2r = tcgen05.make_tmem_copy(
                copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
            )
            etid = tidx % 128
            eh = warp_idx // 4
            thr_copy_t2r = tiled_copy_t2r.get_slice(etid)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            cid = cute.make_identity_tensor((self.bm, self.bn))
            cid_epi = cute.flat_divide(cid, self.epi_tile)
            tTR_c = thr_copy_t2r.partition_D(cid_epi)
            tTR_rAcc = cute.make_rmem_tensor(
                tTR_c[(None, None, None, 0, 0)].shape, Float32
            )
            tTR_rAcc2 = cute.make_rmem_tensor(
                tTR_c[(None, None, None, 0, 0)].shape, Float32
            )
            v = cute.make_rmem_tensor((32,), Float32)
            words = cute.make_rmem_tensor((4,), Int32)
            frag4 = cute.make_rmem_tensor((4,), Float32)
            sEpi4 = cute.make_tensor(
                storage.sEpi.data_ptr(),
                cute.make_layout(
                    (128, self.epi_row_floats // 4, 4),
                    stride=(self.epi_row_floats, 4, 1),
                ),
            )

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            tile = bidx
            # per-tile metadata is prefetched one tile ahead (off the epilogue's critical path)
            nx_info = Int32(0)
            nx_tok = Int32(0)
            nx_wgt = Float32(0.0)
            if tile < total_tiles:
                mt0, nt0 = self.tile_coord(tile, num_mt, n_chunk)
                nx_info = tile_expert[mt0]
                if const_expr(self.mode == 2):
                    nx_tok = perm_tok[mt0 * self.bm + etid]
                    nx_wgt = perm_w[mt0 * self.bm + etid]
            while tile < total_tiles:
                mt, nt = self.tile_coord(tile, num_mt, n_chunk)
                p = mt * self.bm + etid  # TMEM lane == row
                info = nx_info
                tok = nx_tok
                wgt = nx_wgt
                tile_n = tile + grid_n
                if tile_n < total_tiles:
                    mtn, ntn = self.tile_coord(tile_n, num_mt, n_chunk)
                    nx_info = tile_expert[mtn]
                    if const_expr(self.mode == 2):
                        nx_tok = perm_tok[mtn * self.bm + etid]
                        nx_wgt = perm_w[mtn * self.bm + etid]
                vr = info >> 16
                valid = etid < vr
                # warps whose 32 rows are all padding skip their TMEM loads entirely
                wact = (etid // 32) * 32 < vr
                tTR_tAcc = tTR_tAcc_base[
                    (None, None, None, None, None, acc_consumer_state.index)
                ]
                if const_expr(self.mode == 1):
                    I = self.N // 2
                    half_sub = self.bn // 2 // self.epi_n
                    KS = I // 32
                    q4 = cute.make_tensor(
                        cute.recast_ptr(out_q.iterator, dtype=Int32),
                        cute.make_layout(
                            (out_q.shape[0], KS, 4), stride=(I // 8, 4, 1)
                        ),
                    )
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    for s0 in range_constexpr(half_sub // self.eg):
                        if wact:
                            s = eh * (half_sub // self.eg) + s0
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, s)],
                                tTR_rAcc,
                            )
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, s + half_sub)],
                                tTR_rAcc2,
                            )
                            if valid:
                                for i in range_constexpr(32):
                                    h = Float32(0.5) * tTR_rAcc2[i]
                                    v[i] = (h + h * tanh_approx(h)) * tTR_rAcc[i]
                                b = quant32(v, words)
                                kk = (
                                    nt * half_sub + s
                                )  # global 32-col group of the intermediate
                                off = cutlass.Int64(p) * (I // 8) + kk * 4
                                st_global_v4_evict_last(
                                    q4.iterator + off,
                                    words[0],
                                    words[1],
                                    words[2],
                                    words[3],
                                )
                                sf_off = (
                                    (p // 128) * (KS * 128)
                                    + (kk // 4) * 512
                                    + (p % 32) * 16
                                    + ((p % 128) // 32) * 4
                                    + kk % 4
                                )
                                out_sf[sf_off] = Uint8(b)
                else:
                    H = self.N
                    if const_expr(self.use_atomics):
                        acc_pipeline.consumer_wait(acc_consumer_state)
                        for s in range_constexpr(self.bn // self.epi_n):
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, s)],
                                tTR_rAcc,
                            )
                            if valid:
                                base = tok * H + nt * self.bn + s * self.epi_n
                                for c in range_constexpr(self.epi_n // 4):
                                    for j in range_constexpr(4):
                                        frag4[j] = tTR_rAcc[c * 4 + j] * wgt
                                    red_add_v4_f32(
                                        (accbuf.iterator + base + c * 4).toint(),
                                        frag4[0],
                                        frag4[1],
                                        frag4[2],
                                        frag4[3],
                                    )
                    else:
                        # previous bulk reduce from this thread's staging row must have read smem
                        bulk_wait_read0()
                        acc_pipeline.consumer_wait(acc_consumer_state)
                        nsub = self.bn // self.epi_n // self.eg
                        for s0 in range_constexpr(nsub):
                            if wact:
                                s = eh * nsub + s0
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, s)],
                                    tTR_rAcc,
                                )
                                for c in range_constexpr(self.epi_n // 4):
                                    for j in range_constexpr(4):
                                        frag4[j] = tTR_rAcc[c * 4 + j] * wgt
                                    cute.autovec_copy(
                                        frag4,
                                        sEpi4[etid, s * (self.epi_n // 4) + c, None],
                                    )
                        cute.arch.fence_proxy("async.shared", space="cta")
                        if valid:
                            colw = self.bn // self.eg
                            gptr = accbuf.iterator + (
                                tok * H + nt * self.bn + eh * colw
                            )
                            bulk_reduce_add_f32(
                                gptr.toint(),
                                sEpi4[etid, eh * (colw // 4), None].iterator.toint(),
                                colw * 4,
                            )
                        bulk_commit()
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(acc_consumer_state)
                acc_consumer_state.advance()
                tile += grid_n
            if const_expr(self.mode == 2 and not self.use_atomics):
                bulk_wait0()
            tmem.relinquish_alloc_permit()
            self.epilog_sync_barrier.arrive_and_wait()
            tmem._num_allocated_columns = self.num_tmem_alloc_cols
            tmem.free(acc_tmem_ptr)

    @cute.jit
    def run_tile(self, run, r, num_mt, n_chunk):
        R = self.run_len
        rpc = n_chunk // R
        per_chunk = num_mt * rpc
        chunk = run // per_chunk
        rem = run - chunk * per_chunk
        mt = rem // rpc
        rj = rem - mt * rpc
        nt = chunk * n_chunk + rj * R + r
        return mt, nt

    def w_policy(self):
        """L2 policy for streamed weights: evict-first (TMA createpolicy encoding) when each
        weight tile is read about once per call; otherwise the default policy."""
        if self.w_evict_first:
            return cutlass.Int64(0x12F0000000000000)
        return None

    @cute.jit
    def tile_coord(self, tile, num_mt, n_chunk):
        per_chunk = num_mt * n_chunk
        chunk = tile // per_chunk
        rem = tile - chunk * per_chunk
        mt = rem // n_chunk
        nt = chunk * n_chunk + (rem - mt * n_chunk)
        return mt, nt

    def mainloop_s2t_copy_and_partition(self, sSF, tSF):
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(
            tiled_copy_s2t, tCsSF_compact_s2t_
        )
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t


# ---------------------------------------------------------------------------------------------
# Compilation

# ============================================================================================
# Host side: setup (weight re-layout, workspaces, compilation) and run (launch only)
# ============================================================================================
import torch

from ._plan import Plan
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.runtime import make_fake_stream

_COMPILED = {}
G2_ATOMICS = False
TOKSC_T = 1024
B_TILED = True
USE_RUNS = False


def _fake(dtype, shape, align=16):
    order = tuple(range(len(shape) - 1, -1, -1))
    return make_fake_compact_tensor(
        dtype, shape, stride_order=order, assumed_align=align
    )


def _sym():
    return cute.sym_int()


def _get(key, builder):
    fn = _COMPILED.get(key)
    if fn is None:
        fn = builder()
        _COMPILED[key] = fn
    return fn


def compile_all(
    E,
    K,
    H,
    I,
    EL,
    num_sms,
    br=128,
    tpb=8,
    g2_atomics=False,
    r2=1,
    tok_scatter=False,
    mb=False,
    wef=False,
):
    st = make_fake_stream(use_tvm_ffi_env_stream=True)
    opts = "--enable-tvm-ffi"
    out = {}
    for mode in (0, 2):

        def b(mode=mode):
            sT, sTK = _sym(), _sym()
            return cute.compile(
                RouteQuant(E, K, H, EL, mode, tpb, do_quant=not tok_scatter),
                _fake(Float32, (sT, E)),
                _fake(Float32, (E,)),
                _fake(Int32, (sT, K)),
                _fake(Float32, (sT, K)),
                _fake(cutlass.BFloat16, (sT, H)),
                _fake(cutlass.Uint8, (sT, H // 2)),
                _fake(cutlass.Uint8, (sT, H // 32)),
                _fake(Int32, (sTK,)),
                _fake(Int32, (sTK,)),
                _fake(Float32, (sTK,)),
                _fake(Int32, (EL,)),
                _fake(Float32, (sT, H)),
                Int32(0),
                Int32(1),
                Int32(1),
                Float32(1.0),
                st,
                options=opts,
            )

        out["rq%d" % mode] = _get(("rq", E, K, H, EL, mode, tpb, tok_scatter), b)

    def bs():
        sT, sTK, sR = _sym(), _sym(), _sym()
        xq_fake = (
            _fake(cutlass.BFloat16, (sT, H))
            if tok_scatter
            else _fake(cutlass.Uint8, (sT, H // 2))
        )
        return cute.compile(
            Scatter(K, H, EL, fuse_quant=True) if tok_scatter else ScatterA(K, H, EL),
            xq_fake,
            _fake(cutlass.Uint8, (sT, H // 32)),
            _fake(Int32, (sTK,)),
            _fake(Int32, (sTK,)),
            _fake(Float32, (sTK,)),
            _fake(Int32, (EL,)),
            _fake(Int32, (EL,)),
            _fake(Int32, (EL,)),
            _fake(Int32, (_sym(),)),
            _fake(Int32, (4,)),
            _fake(cutlass.Uint8, (sR, H // 2)),
            _fake(cutlass.Uint8, (_sym(),)),
            _fake(Int32, (sR,)),
            _fake(Float32, (sR,)),
            st,
            options=opts,
        )

    out["scatter"] = _get(("scatter", K, H, EL, tok_scatter), bs)

    def bg(mode, N, Kd, Nout_k):
        sR, sT = _sym(), _sym()
        return cute.compile(
            MoEGemm(
                mode,
                N,
                Kd,
                num_sms,
                box_rows=br,
                multi_box=mb,
                w_evict_first=wef,
                use_atomics=(mode == 2 and g2_atomics),
                run_len=(r2 if mode == 2 else 1),
                b_tiled=(B_TILED and Kd % 256 == 0),
            ),
            _fake(cutlass.Uint8, (sR, Kd // 2)),
            _fake(cutlass.Uint8, (_sym(),)),
            _fake(cutlass.Uint8, (EL, N, Kd // 2)),
            _fake(cutlass.Uint8, (_sym(),)),
            _fake(Int32, (_sym(),)),
            _fake(Int32, (4,)),
            _fake(cutlass.Uint8, (sR, Nout_k // 2)),
            _fake(cutlass.Uint8, (_sym(),)),
            _fake(Int32, (sR,)),
            _fake(Float32, (sR,)),
            _fake(Float32, (sT, H)),
            _fake(Int32, (EL,)),
            _fake(Int32, (EL,)),
            Int32(1),
            st,
            options=opts,
        )

    out["g1"] = _get(
        ("g1", I, H, EL, num_sms, br, B_TILED, mb, wef), lambda: bg(1, 2 * I, H, I)
    )
    out["g2"] = _get(
        ("g2", I, H, EL, num_sms, br, g2_atomics, r2, B_TILED, mb, wef),
        lambda: bg(2, H, I, I),
    )

    def bf():
        sT = _sym()
        return cute.compile(
            Finalize(H, EL),
            _fake(Float32, (sT, H)),
            _fake(cutlass.BFloat16, (sT, H)),
            _fake(Int32, (EL,)),
            st,
            options=opts,
        )

    out["fin"] = _get(("fin", H, EL), bf)
    return out


# --------------------------------------------------------------------------------------------
# Host side: launch plan of a token count and launch (the weights are prepared by the caller)
# --------------------------------------------------------------------------------------------


def _workspace(T, K, H, I, EL):
    TK = T * K
    R = ((TK + EL * BM + BM - 1) // BM) * BM
    u8, i32, f32 = torch.uint8, torch.int32, torch.float32
    return {
        "xq": ((T, H // 2), u8, 0),
        "xs": ((T, H // 32), u8, 0),
        "tok_e": ((TK,), i32, 0),
        "tok_slot": ((TK,), i32, 0),
        "tok_w": ((TK,), f32, 0),
        "counts": ((EL,), i32, 0),
        "row_start": ((EL,), i32, 0),
        "cnt": ((EL,), i32, 0),
        "tile_expert": ((R // BM,), i32, 0),
        "meta": ((4,), i32, 0),
        "perm_tok": ((R,), i32, -1),
        "perm_w": ((R,), f32, 0),
        "a1": ((R, H // 2), u8, 0),
        "sfa1": ((R * (H // 32),), u8, 0),
        "a2": ((R, I // 2), u8, 0),
        "sfa2": ((R * (I // 32),), u8, 0),
        "accbuf": ((T, H), f32, 0),
    }


def _cn2(T, H):
    """GEMM2 column-block chunking: the largest divisor of the column-block count whose fp32
    accumulation slab stays within 40 MB."""
    BN = 128
    nt2 = H // BN
    cn2 = 1
    for d in range(1, nt2 + 1):
        if nt2 % d == 0 and T * d * BN * 4 <= (40 << 20):
            cn2 = d
    return cn2


def plan(T, E, K, H, I, EL, num_sms):
    """Launch plan of a ``T``-token call (see ``_plan.Plan``)."""
    # A rows are TMA-loaded in br-row boxes, only ceil(valid rows / br) of them per tile
    br = 16 if T <= 16 else 32
    tpb = 1 if T <= 256 else 8
    cn2 = _cn2(T, H)
    r2 = 1
    if T >= 64 and USE_RUNS:
        for d in range(1, 9):
            if cn2 % d == 0:
                r2 = d
    tok_scatter = T >= TOKSC_T
    # weights read ~once per call (<= 32 assignments per local expert on average): evict-first
    key = (
        E,
        K,
        H,
        I,
        EL,
        num_sms,
        br,
        tpb,
        G2_ATOMICS,
        r2,
        tok_scatter,
        br < T,
        T * K <= 32 * EL,
    )
    params = {"cn1": (2 * I) // 128, "cn2": cn2, "tok_scatter": tok_scatter}
    return Plan(
        key, functools.partial(compile_all, *key), _workspace(T, K, H, I, EL), params
    )


def launch(
    k,
    ws,
    p,
    routing_logits,
    routing_bias,
    topk_ids,
    topk_weights,
    hidden_states,
    w13,
    sf13,
    w2,
    sf2,
    local_expert_offset,
    n_group,
    topk_group,
    routed_scaling_factor,
    routing_mode,
    output,
):
    """Launch one call planned by :func:`plan` (``k``: its built programs, ``ws``: its
    workspace views, ``p``: its launch parameters) into ``output``."""
    rq = k["rq0"] if routing_mode == 0 else k["rq2"]
    rq(
        routing_logits,
        routing_bias,
        topk_ids,
        topk_weights,
        hidden_states,
        ws["xq"],
        ws["xs"],
        ws["tok_e"],
        ws["tok_slot"],
        ws["tok_w"],
        ws["counts"],
        ws["accbuf"],
        local_expert_offset,
        n_group,
        topk_group,
        routed_scaling_factor,
    )
    k["scatter"](
        hidden_states if p["tok_scatter"] else ws["xq"],
        ws["xs"],
        ws["tok_e"],
        ws["tok_slot"],
        ws["tok_w"],
        ws["counts"],
        ws["row_start"],
        ws["cnt"],
        ws["tile_expert"],
        ws["meta"],
        ws["a1"],
        ws["sfa1"],
        ws["perm_tok"],
        ws["perm_w"],
    )
    sfb1 = sf13.view(-1)
    sfb2 = sf2.view(-1)
    k["g1"](
        ws["a1"],
        ws["sfa1"],
        w13,
        sfb1,
        ws["tile_expert"],
        ws["meta"],
        ws["a2"],
        ws["sfa2"],
        ws["perm_tok"],
        ws["perm_w"],
        ws["accbuf"],
        ws["row_start"],
        ws["cnt"],
        p["cn1"],
    )
    k["g2"](
        ws["a2"],
        ws["sfa2"],
        w2,
        sfb2,
        ws["tile_expert"],
        ws["meta"],
        ws["a2"],
        ws["sfa2"],
        ws["perm_tok"],
        ws["perm_w"],
        ws["accbuf"],
        ws["row_start"],
        ws["cnt"],
        p["cn2"],
    )
    k["fin"](ws["accbuf"], output, ws["counts"])
