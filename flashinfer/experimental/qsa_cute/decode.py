# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Paged BF16 decode using the packed backend's warp MMA and online softmax.

One warp owns the twelve heads of one query for a subset of selected tokens.
The warp fetches alternating 16-token tiles into two shared memory buffers.
A second launch merges the split outputs with their FP32 log-sum-exp weights.
"""

import operator

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, cute
from cutlass.cute.runtime import from_dlpack

from .qsa_kernel import (
    LN2,
    LOG2E,
    RESCALE,
    ROW,
    ROWB,
    bf16_hi,
    bf16_lo,
    cp_async16,
    ex2,
    ldsm4,
    ldsm4t,
    lg2,
    pack_bf16,
    quad_max,
    quad_sum,
    rcp,
)


@cute.jit
def load_kv(
    K,
    V,
    I,
    Table,
    Requests,
    Positions,
    row,
    start,
    base,
    lane,
    PAGE_STRIDE: cutlass.Constexpr,
):
    # One lane looks up one selected token. The warp copies each resolved
    # 512-byte row with coalesced loads into the swizzled layout.
    ix = Int32(-1)
    if lane < 16 and start + lane < I.shape[1]:
        ix = I[row, start + lane]
    token = Int32(-1)
    req = Requests[row]
    if (
        ix >= 0
        and ix < Table.shape[1] * 16
        and Int64(ix) <= Positions[row]
        and req >= 0
        and req < Table.shape[0]
    ):
        page = Table[req, ix >> 4]
        if page >= 0 and page < K.shape[0]:
            token = page * PAGE_STRIDE + (ix & 15)
    # Only lanes 0..15 resolve tokens. Out-of-range lanes zero-fill the tile.
    mask = Int32(cute.arch.vote_ballot_sync(token >= 0))
    if mask != 0:
        for side in cutlass.range_constexpr(2):
            src = Int64(K.iterator.toint())
            if cutlass.const_expr(side == 1):
                src = Int64(V.iterator.toint())
            for j in cutlass.range_constexpr(16):
                t = cute.arch.shuffle_sync(token, j)
                ptr = src + Int64(cutlass.max(t, 0)) * 512 + lane * 16
                dst = (
                    base
                    + side * 8192
                    + (lane >> 3) * 2048
                    + j * 128
                    + ((lane & 7) ^ (j & 7)) * 16
                )
                size = cutlass.select_(t >= 0, Int32(16), Int32(0))
                cute.arch.inline_ptx(
                    "cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};",
                    read_only_args=[dst, ptr, size],
                )
            cute.arch.cp_async_commit_group()
    else:
        # Preserve the number of async groups with an empty selection.
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_commit_group()
    return mask


@cute.kernel
def attend(
    Q,
    K,
    V,
    I,
    Table,
    Requests,
    Positions,
    P,
    L,
    PAGE_STRIDE: cutlass.Constexpr,
    SPLITS: cutlass.Constexpr,
):
    row, split, _ = cute.arch.block_idx()
    lane = cute.arch.thread_idx()[0]
    scale_log2 = Float32(LOG2E / 16)
    CH = 16
    allocator = cutlass.utils.SmemAllocator()
    sQ = allocator.allocate_tensor(
        BFloat16, cute.make_layout(12 * ROW), byte_alignment=128
    )
    sKV = allocator.allocate_tensor(
        BFloat16, cute.make_layout(2 * 2 * 16 * 256), byte_alignment=128
    )
    q_s = Int32(sQ.iterator.toint())
    kv_s = Int32(sKV.iterator.toint())
    q_g = Int64(Q.iterator.toint()) + Int64(row) * 12 * 512
    for h in cutlass.range_constexpr(12):
        cp_async16(q_s + h * ROWB + lane * 16, q_g + h * 512 + lane * 16)
    cute.arch.cp_async_commit_group()
    mask = load_kv(
        K, V, I, Table, Requests, Positions, row, split * 16, kv_s, lane, PAGE_STRIDE
    )
    acc = cute.make_rmem_tensor((32, 4), Float32)
    for j in cutlass.range_constexpr(32):
        for e in cutlass.range_constexpr(4):
            acc[j, e] = Float32(0)
    c_frag = cute.make_rmem_tensor((4, 1, 1), Float32)
    m0 = Float32(-float("inf"))
    m1 = Float32(-float("inf"))
    l0 = Float32(0)  # sums of BF16-rounded probabilities (normalizer)
    l1 = Float32(0)
    e0 = Float32(0)  # exact sums (LSE)
    e1 = Float32(0)

    atom = cute.make_mma_atom(
        cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
    )
    a_frag = cute.make_rmem_tensor((8, 1, 1), BFloat16)
    a_u = cute.recast_tensor(a_frag, Uint32)
    b0 = cute.make_rmem_tensor((4, 1, 1), BFloat16)
    b1 = cute.make_rmem_tensor((4, 1, 1), BFloat16)
    b0_u = cute.recast_tensor(b0, Uint32)
    b1_u = cute.recast_tensor(b1, Uint32)
    p_frag = cute.make_rmem_tensor((8, 1, 1), BFloat16)
    p_u = cute.recast_tensor(p_frag, Uint32)
    s0a = cute.make_rmem_tensor((4, 1, 1), Float32)
    s0b = cute.make_rmem_tensor((4, 1, 1), Float32)
    s1a = cute.make_rmem_tensor((4, 1, 1), Float32)
    s1b = cute.make_rmem_tensor((4, 1, 1), Float32)

    arow = lane % 16
    ahead = arow
    if arow >= 12:
        ahead = arow - 8
    qa_s = q_s + ahead * ROWB + (lane // 16) * 16
    k_lane = (lane // 16) * 8 + (lane % 8)
    v_lane = ((lane // 8) % 2) * 8 + (lane % 8)
    k_half = (lane // 8) % 2
    v_half = lane // 16
    col0 = (lane % 4) * 2

    # Every warp handles a disjoint subset of the selected positions.
    tile_count = (I.shape[1] + 15) // 16
    steps = (tile_count + SPLITS - 1 - split) // SPLITS
    for step in cutlass.range(steps, unroll=1):
        stage = step & 1
        nxt = Int32(0)
        if step + 1 < steps:
            begin = ((step + 1) * SPLITS + split) * 16
            nxt = load_kv(
                K,
                V,
                I,
                Table,
                Requests,
                Positions,
                row,
                begin,
                kv_s + (1 - stage) * 16384,
                lane,
                PAGE_STRIDE,
            )
            # The last two groups belong to the next K/V tile.
            cute.arch.cp_async_wait_group(2)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_warp()
        if mask != 0:
            ok_ = stage * 16384 + k_lane * 128
            ov_ = stage * 16384 + v_lane * 128
            sk = (ok_ >> 7) & 7
            sv = (ov_ >> 7) & 7
            # 128B swizzle: 16-byte chunk j of row r lives at chunk j ^ (r % 8).
            kbase = kv_s + ok_
            vbase = kv_s + ov_ + CH * 512
            kr = [kbase + (((2 * jx) + k_half) ^ sk) * 16 for jx in range(4)]
            vr = [vbase + (((2 * jx) + v_half) ^ sv) * 16 for jx in range(4)]
            for e in cutlass.range_constexpr(4):
                s0a[e] = Float32(0)
                s0b[e] = Float32(0)
                s1a[e] = Float32(0)
                s1b[e] = Float32(0)
            for kk in cutlass.range_constexpr(16):
                kb = ldsm4(kr[kk % 4] + (kk // 4) * (CH * 128))
                qa = ldsm4(qa_s + kk * 32)
                for e in cutlass.range_constexpr(4):
                    a_u[e] = qa[e]
                b0_u[0] = kb[0]
                b0_u[1] = kb[1]
                b1_u[0] = kb[2]
                b1_u[1] = kb[3]
                if cutlass.const_expr(kk % 2 == 0):
                    cute.gemm(atom, s0a, a_frag, b0, s0a)
                    cute.gemm(atom, s1a, a_frag, b1, s1a)
                else:
                    cute.gemm(atom, s0b, a_frag, b0, s0b)
                    cute.gemm(atom, s1b, a_frag, b1, s1b)
            y = cute.make_rmem_tensor((8,), Float32)
            for e in cutlass.range_constexpr(4):
                y[e] = (s0a[e] + s0b[e]) * scale_log2
                y[4 + e] = (s1a[e] + s1b[e]) * scale_log2
            for e in cutlass.range_constexpr(8):
                col = col0 + (e % 2) + (e // 4) * 8
                y[e] = cutlass.select_(
                    ((mask >> col) & 1) != 0, y[e], Float32(-float("inf"))
                )
            mx0 = cute.arch.fmax(cute.arch.fmax(y[0], y[1]), cute.arch.fmax(y[4], y[5]))
            mx1 = cute.arch.fmax(cute.arch.fmax(y[2], y[3]), cute.arch.fmax(y[6], y[7]))
            mx0 = quad_max(mx0)
            mx1 = quad_max(mx1)
            need = mx0 > m0 + RESCALE or mx1 > m1 + RESCALE
            nres = Int32(0)
            if cute.arch.vote_ballot_sync(need) != 0:
                nres = Int32(1)
            # A 0/1-trip loop keeps the rare rescale out of the common path.
            for _r in cutlass.range(nres, unroll=1):
                n0 = cute.arch.fmax(m0, mx0)
                n1 = cute.arch.fmax(m1, mx1)
                corr0 = ex2(m0 - n0)
                corr1 = ex2(m1 - n1)
                m0 = n0
                m1 = n1
                l0 = l0 * corr0
                l1 = l1 * corr1
                e0 = e0 * corr0
                e1 = e1 * corr1
                for j in cutlass.range_constexpr(32):
                    acc[j, 0] = acc[j, 0] * corr0
                    acc[j, 1] = acc[j, 1] * corr0
                    acc[j, 2] = acc[j, 2] * corr1
                    acc[j, 3] = acc[j, 3] * corr1
            pv = cute.make_rmem_tensor((8,), Float32)
            for e in cutlass.range_constexpr(8):
                b = m0
                if cutlass.const_expr(e % 4 >= 2):
                    b = m1
                pv[e] = ex2(y[e] - b)
            e0 = e0 + (pv[0] + pv[1]) + (pv[4] + pv[5])
            e1 = e1 + (pv[2] + pv[3]) + (pv[6] + pv[7])
            for e in cutlass.range_constexpr(4):
                p_u[e] = pack_bf16(pv[2 * e], pv[2 * e + 1])
            for e in cutlass.range_constexpr(4):
                pv[2 * e] = bf16_lo(p_u[e])
                pv[2 * e + 1] = bf16_hi(p_u[e])
            l0 = l0 + (pv[0] + pv[1]) + (pv[4] + pv[5])
            l1 = l1 + (pv[2] + pv[3]) + (pv[6] + pv[7])
            for nn in cutlass.range_constexpr(16):
                vb = ldsm4t(vr[nn % 4] + (nn // 4) * (CH * 128))
                b0_u[0] = vb[0]
                b0_u[1] = vb[1]
                b1_u[0] = vb[2]
                b1_u[1] = vb[3]
                for e in cutlass.range_constexpr(4):
                    c_frag[e] = acc[2 * nn, e]
                cute.gemm(atom, c_frag, p_frag, b0, c_frag)
                for e in cutlass.range_constexpr(4):
                    acc[2 * nn, e] = c_frag[e]
                for e in cutlass.range_constexpr(4):
                    c_frag[e] = acc[2 * nn + 1, e]
                cute.gemm(atom, c_frag, p_frag, b1, c_frag)
                for e in cutlass.range_constexpr(4):
                    acc[2 * nn + 1, e] = c_frag[e]
        cute.arch.sync_warp()
        mask = nxt

    # Keep the unrounded FP32 state between the split and merge launches.
    for part in cutlass.range_constexpr(2):
        h = lane // 4 + 8 * part
        mx = m0 if part == 0 else m1
        denom = quad_sum(l0 if part == 0 else l1)
        exact = quad_sum(e0 if part == 0 else e1)
        inv = Float32(0)
        logsum = Float32(-float("inf"))
        if denom > 0:
            inv = rcp(denom)
            logsum = mx + lg2(exact)
        if h < 12:
            if lane % 4 == 0:
                L[row, h, split] = logsum
            for j in cutlass.range_constexpr(32):
                d = j * 8 + col0
                x = acc[j, 2 * part] * inv
                y1 = acc[j, 2 * part + 1] * inv
                dst = (
                    Int64(P.iterator.toint())
                    + (((Int64(row) * 12 + h) * SPLITS + split) * 256 + d) * 4
                )
                cute.arch.inline_ptx(
                    "st.global.v2.f32 [{$r0}], { {$r1}, {$r2} };",
                    read_only_args=[dst, x, y1],
                )


@cute.kernel
def combine(P, L, O, LSE, SPLITS: cutlass.Constexpr):
    row, h, group = cute.arch.block_idx()
    lane = cute.arch.thread_idx()[0]
    d = group * 32 + lane
    N = (SPLITS + 31) // 32
    weights = cute.make_rmem_tensor((N,), Float32)
    maximum = Float32(-float("inf"))
    for j in cutlass.range_constexpr(N):
        weights[j] = Float32(-float("inf"))
        if j * 32 + lane < SPLITS:
            weights[j] = L[row, h, j * 32 + lane]
        maximum = cute.arch.fmax(maximum, weights[j])
    maximum = cute.arch.warp_reduction(maximum, cute.arch.fmax)
    pivot = cutlass.select_(maximum == -float("inf"), Float32(0), maximum)
    # Empty splits have log-mass -inf. Pivot at zero for an empty row so
    # all weights vanish, output is zero, and log2(total) yields -inf.
    total = Float32(0)
    for j in cutlass.range_constexpr(N):
        weights[j] = ex2(weights[j] - pivot)
        total = total + weights[j]
    total = cute.arch.warp_reduction(total, operator.add)
    accum = cute.make_rmem_tensor((4,), Float32)
    for i in cutlass.range_constexpr(4):
        accum[i] = Float32(0)
    for i in cutlass.range_constexpr(SPLITS):
        coeff = cute.arch.shuffle_sync(weights[i // 32], i % 32)
        accum[i % 4] = accum[i % 4] + coeff * P[row, h, i, d]
    val = (accum[0] + accum[1]) + (accum[2] + accum[3])
    O[row, h, d] = BFloat16(val * rcp(cute.arch.fmax(total, Float32(1))))
    if group == 0 and lane == 0:
        LSE[h, row] = (pivot + lg2(total)) * LN2


@cute.jit
def launch(
    Q,
    K,
    V,
    I,
    Table,
    Requests,
    Positions,
    O,
    LSE,
    P,
    L,
    PAGE_STRIDE: cutlass.Constexpr,
    SPLITS: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    attend(
        Q,
        K,
        V,
        I,
        Table,
        Requests,
        Positions,
        P,
        L,
        PAGE_STRIDE,
        SPLITS,
    ).launch(grid=(Q.shape[0], SPLITS, 1), block=(32, 1, 1), stream=stream)
    combine(P, L, O, LSE, SPLITS).launch(
        grid=(Q.shape[0], 12, 8), block=(32, 1, 1), stream=stream
    )


_compiled = {}


def run(q, k, v, indices, table, request_ids, positions):
    rows = q.shape[0]
    # Expose at least 384 CTAs where possible, at most 128 per row.
    splits = 1
    while splits < 128 and splits * rows < 384:
        splits *= 2
    page_stride = k.stride(0) // 256
    out = torch.empty_like(q)
    lse = torch.empty((12, rows), device=q.device, dtype=torch.float32)
    partial = torch.empty((rows, 12, splits, 256), device=q.device, dtype=torch.float32)
    logs = torch.empty((rows, 12, splits), device=q.device, dtype=torch.float32)
    tensors = (q, k, v, indices, table, request_ids, positions, out, lse, partial, logs)
    key = (
        q.device.index,
        page_stride,
        splits,
        tuple((t.shape, t.stride(), t.dtype) for t in tensors),
    )
    stream = torch.cuda.current_stream(q.device).cuda_stream
    if key not in _compiled:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up qsa_paged_decode for this shape before capture")
        views = [
            from_dlpack(
                t,
                assumed_align=16 if t.dtype == torch.bfloat16 else t.element_size(),
                enable_tvm_ffi=True,
            )
            for t in tensors
        ]
        _compiled[key] = cute.compile(
            launch,
            *views,
            page_stride,
            splits,
            cuda.CUstream(stream),
            options="--enable-tvm-ffi",
        )
    _compiled[key](*tensors, stream)
    return out, lse
