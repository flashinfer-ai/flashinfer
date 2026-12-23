# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""tcgen05 (UMMA) dense-chunk bitmap/indexed QSA.

A CTA owns TQ consecutive query tokens of one KV head; their TQ*12 grouped
query heads are the M=128 rows of the MMA tile.  The CTA has 16 warps.  A
producer warp (warp 7) loads Q with one TMA box per 64-dim block at kernel
start and streams dense 64-key K/V chunks of the CTA key range, with separate
K and V barriers so a K stage is refilled as soon as its QK MMA has completed.
One MMA warp (warp 3) issues S = Q K^T into a double-buffered TMEM S (chunk 0
reads Q from shared memory, later chunks a TMEM copy of Q made by the softmax
warps) and O += P V into TMEM O.  Twelve softmax warps (warp % 4 < 3, i.e.
TMEM lane quadrants 0..2, so TQ <= 8) each own 32 rows and one of NPART = 4
column parts: 16 S columns and 64 O columns per thread, with the row maximum
and the sums exchanged across the four parts through shared memory.  They
apply the token's selection bits for the chunk, keep an FP32 online softmax in
the log2 domain with lazy rescaling and write BF16 P to shared memory.  The
epilogue reads O from TMEM and writes coalesced FP32 and BF16 rows plus the
natural-log LSE.
"""

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import blackwell_helpers

from .qsa_kernel import (
    LN2,
    LOG2E,
    RESCALE,
    bf16_hi,
    bf16_lo,
    ex2,
    lds8,
    lds32,
    lds_f32x4,
    ldsf32,
    lg2,
    mbar_arrive,
    mbar_expect,
    mbar_init,
    mbar_wait,
    msb,
    named_barrier,
    pack_bf16,
    rcp,
    red_or,
    sts8,
    sts32,
    stsf32,
    tma_rows,
)

M = 128  # MMA rows (TQ * 12 grouped heads)
NPART = 4  # column parts per row (softmax warps = 4 * NPART)
# Softmax warps own TMEM lane quadrants 0..2 (warp % 4 < 3, rows < 96, so
# TQ <= 8); the MMA and producer warps sit on quadrant 3 (SMSP 3), which has
# no softmax work.  16 warps keep 128 registers per thread available.
SOFT = 3 * NPART
MMA_WARP = 3
PROD_WARP = 7
THREADS = 4 * NPART * 32
CPT = 64 // NPART  # S columns per softmax thread
OCT = 256 // NPART  # O columns per softmax thread
TMEM_COLS = 512
SROW = 272  # epilogue staging row stride in bytes (64 floats + 16 B pad)


@cute.jit
def tmem_ld32(taddr: Int32):
    """32 consecutive TMEM columns of this thread's lane (load + wait)."""
    regs = ", ".join(f"{{$w{i}}}" for i in range(32))
    return cute.arch.inline_ptx(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 { "
        + regs
        + " }, [{$r0}]; tcgen05.wait::ld.sync.aligned;",
        write_only_types=[Float32] * 32,
        read_only_args=[taddr],
    )


@cute.jit
def tmem_ld16(taddr: Int32):
    """16 consecutive TMEM columns of this thread's lane (load + wait)."""
    regs = ", ".join(f"{{$w{i}}}" for i in range(16))
    return cute.arch.inline_ptx(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 { "
        + regs
        + " }, [{$r0}]; tcgen05.wait::ld.sync.aligned;",
        write_only_types=[Float32] * 16,
        read_only_args=[taddr],
    )


@cute.jit
def tmem_ld64(taddr: Int32):
    """64 consecutive TMEM columns of this thread's lane (load + wait)."""
    regs = ", ".join(f"{{$w{i}}}" for i in range(64))
    return cute.arch.inline_ptx(
        "tcgen05.ld.sync.aligned.32x32b.x64.b32 { "
        + regs
        + " }, [{$r0}]; tcgen05.wait::ld.sync.aligned;",
        write_only_types=[Float32] * 64,
        read_only_args=[taddr],
    )


@cute.jit
def tmem_st64(taddr: Int32, vals):
    regs = ", ".join(f"{{$r{i + 1}}}" for i in range(64))
    cute.arch.inline_ptx(
        "tcgen05.st.sync.aligned.32x32b.x64.b32 [{$r0}], { "
        + regs
        + " }; tcgen05.wait::st.sync.aligned;",
        read_only_args=[taddr] + [vals[j] for j in range(64)],
    )


@cute.jit
def tmem_st32(taddr: Int32, vals):
    regs = ", ".join(f"{{$r{i + 1}}}" for i in range(32))
    cute.arch.inline_ptx(
        "tcgen05.st.sync.aligned.32x32b.x32.b32 [{$r0}], { "
        + regs
        + " }; tcgen05.wait::st.sync.aligned;",
        read_only_args=[taddr] + [vals[j] for j in range(32)],
    )


@cute.jit
def lds_u32x4(addr: Int32):
    return cute.arch.inline_ptx(
        "ld.shared.v4.b32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
        write_only_types=[Uint32, Uint32, Uint32, Uint32],
        read_only_args=[addr],
    )


@cute.jit
def sts_v4(addr: Int32, a: Uint32, b: Uint32, c: Uint32, d: Uint32):
    cute.arch.inline_ptx(
        "st.shared.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
        read_only_args=[addr, a, b, c, d],
    )


@cute.jit
def sts_f32x4(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32):
    cute.arch.inline_ptx(
        "st.shared.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
        read_only_args=[addr, a, b, c, d],
    )


@cute.jit
def mul2(a0: Float32, a1: Float32, b0: Float32, b1: Float32):
    """Packed FP32x2 multiply (one Blackwell f32x2 instruction)."""
    return cute.arch.inline_ptx(
        "{ .reg .b64 x, y, z; mov.b64 x, { {$r0}, {$r1} }; "
        "mov.b64 y, { {$r2}, {$r3} }; mul.rn.ftz.f32x2 z, x, y; "
        "mov.b64 { {$w0}, {$w1} }, z; }",
        write_only_types=[Float32, Float32],
        read_only_args=[a0, a1, b0, b1],
    )


@cute.jit
def add2(a0: Float32, a1: Float32, b0: Float32, b1: Float32):
    """Packed FP32x2 add (one Blackwell f32x2 instruction)."""
    return cute.arch.inline_ptx(
        "{ .reg .b64 x, y, z; mov.b64 x, { {$r0}, {$r1} }; "
        "mov.b64 y, { {$r2}, {$r3} }; add.rn.ftz.f32x2 z, x, y; "
        "mov.b64 { {$w0}, {$w1} }, z; }",
        write_only_types=[Float32, Float32],
        read_only_args=[a0, a1, b0, b1],
    )


def tree2(vals):
    """Sum with packed FP32x2 adds (pairs of partial sums), at trace time."""
    acc = [(vals[2 * j], vals[2 * j + 1]) for j in range(len(vals) // 2)]
    while len(acc) > 1:
        acc = [
            add2(acc[2 * j][0], acc[2 * j][1], acc[2 * j + 1][0], acc[2 * j + 1][1])
            for j in range(len(acc) // 2)
        ]
    return acc[0][0] + acc[0][1]


def tree(vals, op):
    """Balanced reduction (short dependency chains), unrolled at trace time."""
    while len(vals) > 1:
        vals = [op(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)] + (
            [vals[-1]] if len(vals) % 2 else []
        )
    return vals[0]


@cute.jit
def umma_commit(bar_ptr):
    with cute.arch.elect_one():
        tcgen05.commit(bar_ptr, None, tcgen05.CtaGroup.ONE)


@cute.jit
def issue_half(
    atom,
    tma,
    sKV,
    sBar,
    bar_idx: cutlass.Constexpr,
    base,
    group,
    st: cutlass.Constexpr,
    V_HALF: cutlass.Constexpr,
    CH: cutlass.Constexpr,
):
    """K (V_HALF=0) or V (V_HALF=1) rows [base, base+CH) into stage st."""
    for blk in cutlass.range_constexpr(4):
        tma_rows(
            atom,
            tma,
            sKV.iterator + (st * 2 * CH * 256 + V_HALF * CH * 256 + blk * CH * 64),
            base,
            blk * 64,
            group,
            sBar.iterator + bar_idx,
            CH,
        )


@cute.kernel
def tc_kernel(
    Q,
    K,
    V,
    SEL,
    LO,
    HI,
    BB,
    TB,
    O,
    O32,
    LSE,
    DBG,
    Q_atom,
    Q_tma,
    K_atom,
    K_tma,
    V_atom,
    V_tma,
    qk_mma: cute.TiledMma,
    qk_ss: cute.TiledMma,
    pv_mma: cute.TiledMma,
    q_layout: cute.ComposedLayout,
    k_layout: cute.ComposedLayout,
    v_layout: cute.ComposedLayout,
    p_layout: cute.ComposedLayout,
    scale_log2: Float32,
    INDEXED: cutlass.Constexpr,
    TQ: cutlass.Constexpr,
    CH: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    DEBUG: cutlass.Constexpr,
):
    T = Q.shape[0]
    HQ = Q.shape[1]
    MW = (T + 31) // 32
    MWP = MW + CH // 32 + 1
    WID = SEL.shape[1]
    KT = (TQ + SOFT - 1) // SOFT  # tokens per softmax warp in the mask build
    LIVEQ = (TQ * 12 + 31) // 32  # row groups holding real rows
    g, tile_raw, _ = cute.arch.block_idx()
    tile = cute.arch.grid_dim()[1] - 1 - tile_raw
    t0 = tile * TQ
    tid = cute.arch.thread_idx()[0]
    lane = tid % 32
    warp = tid // 32
    sw = (warp // 4) * 3 + warp % 4  # softmax warp index (if warp % 4 < 3)
    cta = tile_raw * cute.arch.grid_dim()[0] + g
    if cutlass.const_expr(DEBUG):
        if tid == 0:
            DBG[cta, 0] = cute.arch.globaltimer()

    allocator = cutlass.utils.SmemAllocator()
    sQ = allocator.allocate_tensor(
        BFloat16, q_layout.outer, byte_alignment=1024, swizzle=q_layout.inner
    )
    sKV = allocator.allocate_tensor(
        BFloat16, cute.make_layout(STAGES * 2 * CH * 256), byte_alignment=1024
    )
    sP = allocator.allocate_tensor(
        BFloat16, p_layout.outer, byte_alignment=1024, swizzle=p_layout.inner
    )
    sMask = allocator.allocate_tensor(
        Int32, cute.make_layout(TQ * MWP), byte_alignment=16
    )
    NBP = 4 if INDEXED else (SEL.shape[1] + 15) // 16 * 16
    sSelRow = allocator.allocate_tensor(
        Int32, cute.make_layout(TQ * NBP // 4), byte_alignment=16
    )
    sRange = allocator.allocate_tensor(
        Int32, cute.make_layout(2 * TQ + 2), byte_alignment=16
    )
    sX = allocator.allocate_tensor(
        Float32, cute.make_layout(4 * NPART * M), byte_alignment=16
    )
    NBAR = 4 * STAGES + 6
    sBar = allocator.allocate_tensor(Int64, cute.make_layout(NBAR), byte_alignment=16)
    sTaddr = allocator.allocate_tensor(Int32, cute.make_layout(4), byte_alignment=16)

    kv_s = Int32(sKV.iterator.toint())
    sq_s = Int32(sQ.iterator.toint())
    p_s = Int32(sP.iterator.toint())
    mask_s = Int32(sMask.iterator.toint())
    sel_s = Int32(sSelRow.iterator.toint())
    x_s = Int32(sX.iterator.toint())
    bar_s = Int32(sBar.iterator.toint())
    # Barrier slots: K full, V full, K empty, V empty (per stage), S full (x2),
    # P full, PV done, Q full.
    KF = 0
    VF = STAGES
    KE = 2 * STAGES
    VE = 3 * STAGES
    SF = 4 * STAGES
    PF = 4 * STAGES + 2
    PD = 4 * STAGES + 3
    QF = 4 * STAGES + 4
    QT = 4 * STAGES + 5  # Q copied into TMEM
    QCOL = 2 * CH + 256  # TMEM column of Q (A operand of the QK MMA)

    # ---- Producer: barriers, Q (no dependency), then the first K/V chunks as
    # soon as the bitmap key range is known (row bounds only).
    if warp == PROD_WARP:
        if lane == 0:
            for b in cutlass.range_constexpr(NBAR):
                cnt = 1
                if cutlass.const_expr(b == PF):
                    cnt = NPART * 32 * LIVEQ
                if cutlass.const_expr(b == QT):
                    cnt = SOFT * 32  # Q copy by every softmax thread
                mbar_init(bar_s + b * 8, Int32(cnt))
            cute.arch.inline_ptx("fence.mbarrier_init.release.cluster;")
        cpasync.prefetch_descriptor(Q_atom)
        cpasync.prefetch_descriptor(K_atom)
        cpasync.prefetch_descriptor(V_atom)
        cute.arch.sync_warp()
        if lane == 0:
            mbar_expect(bar_s + QF * 8, Int32(4 * 12 * TQ * 128))
        cute.arch.sync_warp()
        for blk in cutlass.range_constexpr(4):
            tile_q = cute.local_tile(
                cute.domain_offset((g * 12, t0, blk * 64), Q_tma),
                (12, TQ, 64),
                (0, 0, 0),
            )
            storage = cute.make_tensor(
                sQ.iterator + blk * M * 64,
                cute.make_layout((12, TQ, 64), stride=(64, 768, 1)),
            )
            dst, src = cpasync.tma_partition(
                Q_atom,
                0,
                cute.make_layout(1),
                cute.group_modes(storage, 0, 3),
                cute.group_modes(tile_q, 0, 3),
            )
            cute.copy(Q_atom, src, dst, tma_bar_ptr=sBar.iterator + QF)
        if cutlass.const_expr(not INDEXED):
            tt = t0 + lane
            a = Int32(T)
            b = Int32(-1)
            if lane < TQ and tt < T:
                a = cutlass.max(LO[tt], 0)
                b = cutlass.min(HI[tt], T - 1)
                if a > b:
                    a = Int32(T)
                    b = Int32(-1)
            for sh in cutlass.range_constexpr(5):
                a = cutlass.min(a, cute.arch.shuffle_sync_bfly(a, 1 << sh))
                b = cutlass.max(b, cute.arch.shuffle_sync_bfly(b, 1 << sh))
            ra = a & Int32(~31)
            nc = Int32(0)
            if b >= a:
                nc = (b - ra) // CH + 1
            if lane == 0:
                sRange[0] = ra
                sRange[1] = nc
            if cutlass.const_expr(DEBUG):
                if lane == 0:
                    DBG[cta, 29] = cute.arch.globaltimer()
            # Only K of chunk 0 is requested before the CTA barrier: it gates
            # the first MMA, and the start-up burst is bandwidth bound.
            if nc > 0:
                if lane == 0:
                    mbar_expect(bar_s + KF * 8, Int32(CH * 512))
                cute.arch.sync_warp()
                issue_half(K_atom, K_tma, sKV, sBar, KF, ra, g, 0, 0, CH)
    if warp == MMA_WARP:
        cute.arch.alloc_tmem(TMEM_COLS, sTaddr.iterator)
        cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.inline_ptx("tcgen05.fence::before_thread_sync;")

    if warp % 4 < 3:
        # ---- Selection bitmask of each token over absolute key positions.
        for kt in cutlass.range_constexpr(KT):
            i = sw + kt * SOFT
            if i < TQ:
                msk = mask_s + i * (MWP * 4)
                for j in cutlass.range_constexpr((MWP + 31) // 32):
                    if j * 32 + lane < MWP:
                        sts32(msk + (j * 32 + lane) * 4, Int32(0))
        cute.arch.sync_warp()
        if cutlass.const_expr(INDEXED):
            NI = (WID + 31) // 32
            idxv = cute.make_rmem_tensor((KT * NI,), Int32)
            for kt in cutlass.range_constexpr(KT):
                t = t0 + sw + kt * SOFT
                for j in cutlass.range_constexpr(NI):
                    idxv[kt * NI + j] = Int32(-1)
                    if sw + kt * SOFT < TQ and t < T and j * 32 + lane < WID:
                        idxv[kt * NI + j] = SEL[t, j * 32 + lane]
            for kt in cutlass.range_constexpr(KT):
                i = sw + kt * SOFT
                if i < TQ:
                    msk = mask_s + i * (MWP * 4)
                    for j in cutlass.range_constexpr(NI):
                        idx = idxv[kt * NI + j]
                        if idx >= 0 and idx < T:
                            red_or(msk + (idx >> 5) * 4, Int32(1) << (idx & 31))
            cute.arch.sync_warp()
            for kt in cutlass.range_constexpr(KT):
                i = sw + kt * SOFT
                if i < TQ:
                    msk = mask_s + i * (MWP * 4)
                    wv = Int32(0)
                    if lane < MW:
                        wv = lds32(msk + lane * 4)
                    nz = cute.arch.vote_ballot_sync(wv != 0)
                    first = Int32(T)
                    last = Int32(-1)
                    if nz != 0:
                        lw = msb(nz)
                        fw = msb(nz & (Int32(0) - nz))
                        fword = cute.arch.shuffle_sync(wv, fw)
                        lword = cute.arch.shuffle_sync(wv, lw)
                        first = fw * 32 + msb(fword & (Int32(0) - fword))
                        last = lw * 32 + msb(lword)
                    if lane == 0:
                        sRange[2 + i] = first
                        sRange[2 + TQ + i] = last
        else:
            NB = SEL.shape[1]
            NR = (NB + 31) // 32
            rowv = cute.make_rmem_tensor((KT * NR,), Int32)
            meta = cute.make_rmem_tensor((KT * 4,), Int32)
            for kt in cutlass.range_constexpr(KT):
                t = t0 + sw + kt * SOFT
                for j in cutlass.range_constexpr(NR):
                    rowv[kt * NR + j] = Int32(0)
                for e in cutlass.range_constexpr(4):
                    meta[kt * 4 + e] = Int32(0)
                if sw + kt * SOFT < TQ and t < T:
                    for j in cutlass.range_constexpr(NR):
                        if j * 32 + lane < NB:
                            rowv[kt * NR + j] = Int32(SEL[t, j * 32 + lane])
                    meta[kt * 4 + 0] = LO[t]
                    meta[kt * 4 + 1] = HI[t]
                    meta[kt * 4 + 2] = BB[t]
                    meta[kt * 4 + 3] = TB[t]
            for kt in cutlass.range_constexpr(KT):
                i = sw + kt * SOFT
                t = t0 + i
                if i < TQ and t < T:
                    selrow = sel_s + i * NBP
                    msk = mask_s + i * (MWP * 4)
                    for j in cutlass.range_constexpr(NR):
                        if j * 32 + lane < NB:
                            sts8(selrow + j * 32 + lane, rowv[kt * NR + j])
                    cute.arch.sync_warp()
                    s_lo = cutlass.max(meta[kt * 4 + 0], 0)
                    s_hi = cutlass.min(meta[kt * 4 + 1], T - 1)
                    bb = meta[kt * 4 + 2]
                    tb = meta[kt * 4 + 3]
                    for wi in cutlass.range_constexpr(MW):
                        s = wi * 32 + lane
                        blk = bb + ((s - tb) >> 2)
                        blk = cutlass.min(cutlass.max(blk, 0), NB - 1)
                        word = cute.arch.vote_ballot_sync(
                            lds8(selrow + blk) != 0 and s >= s_lo and s <= s_hi
                        )
                        if lane == 0:
                            sts32(msk + wi * 4, word)
        if cutlass.const_expr(DEBUG):
            if tid == 0:
                DBG[cta, 7] = cute.arch.globaltimer()
    cute.arch.sync_threads()
    cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")
    if cutlass.const_expr(DEBUG):
        if tid == 0:
            DBG[cta, 1] = cute.arch.globaltimer()

    # ---- Chunk range of the CTA, identical in every warp.
    ra = Int32(0)
    nchunks = Int32(0)
    if cutlass.const_expr(INDEXED):
        r0 = sRange[2]
        r1 = sRange[2 + TQ]
        for i in cutlass.range_constexpr(1, TQ):
            r0 = cutlass.min(r0, sRange[2 + i])
            r1 = cutlass.max(r1, sRange[2 + TQ + i])
        ra = r0 & Int32(~31)
        if r1 >= r0:
            nchunks = (r1 - ra) // CH + 1
    else:
        ra = sRange[0]
        nchunks = sRange[1]
    taddr = sTaddr[0]

    if warp == PROD_WARP:
        if cutlass.const_expr(INDEXED):
            if nchunks > 0:
                if lane == 0:
                    mbar_expect(bar_s + KF * 8, Int32(CH * 512))
                cute.arch.sync_warp()
                issue_half(K_atom, K_tma, sKV, sBar, KF, ra, g, 0, 0, CH)
        if nchunks > 0:
            # The rest of the initial stages once K of chunk 0 has landed.
            mbar_wait(bar_s + KF * 8, 0)
            if lane == 0:
                mbar_expect(bar_s + VF * 8, Int32(CH * 512))
            cute.arch.sync_warp()
            issue_half(V_atom, V_tma, sKV, sBar, VF, ra, g, 0, 1, CH)
        for st in cutlass.range_constexpr(1, STAGES):
            if st < nchunks:
                if lane == 0:
                    mbar_expect(bar_s + (KF + st) * 8, Int32(CH * 512))
                cute.arch.sync_warp()
                issue_half(
                    K_atom, K_tma, sKV, sBar, KF + st, ra + st * CH, g, st, 0, CH
                )
                if lane == 0:
                    mbar_expect(bar_s + (VF + st) * 8, Int32(CH * 512))
                cute.arch.sync_warp()
                issue_half(
                    V_atom, V_tma, sKV, sBar, VF + st, ra + st * CH, g, st, 1, CH
                )
        for c in cutlass.range(STAGES, nchunks, unroll=1):
            stage = c % STAGES
            ph = ((c - STAGES) // STAGES) & 1
            for st in cutlass.range_constexpr(STAGES):
                if stage == st:
                    mbar_wait(bar_s + (KE + st) * 8, ph)
                    if lane == 0:
                        mbar_expect(bar_s + (KF + st) * 8, Int32(CH * 512))
                    cute.arch.sync_warp()
                    issue_half(
                        K_atom, K_tma, sKV, sBar, KF + st, ra + c * CH, g, st, 0, CH
                    )
                    mbar_wait(bar_s + (VE + st) * 8, ph)
                    if lane == 0:
                        mbar_expect(bar_s + (VF + st) * 8, Int32(CH * 512))
                    cute.arch.sync_warp()
                    issue_half(
                        V_atom, V_tma, sKV, sBar, VF + st, ra + c * CH, g, st, 1, CH
                    )
    elif warp == MMA_WARP:
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, sTaddr.iterator)
        qk_thr = qk_mma.get_slice(0)
        pv_thr = pv_mma.get_slice(0)
        tA_frag = qk_mma.make_fragment_A(qk_mma.partition_shape_A((M, 256)))
        tmem_bf = cute.arch.retrieve_tmem_ptr(BFloat16, 16, sTaddr.iterator)
        tA_q = cute.make_tensor(tmem_bf + QCOL * 2, tA_frag.layout)
        tA_p = pv_mma.make_fragment_A(pv_thr.partition_A(sP[None, None, 0]))
        acc_s = qk_mma.make_fragment_C(qk_mma.partition_shape_C((M, CH)))
        acc_o = pv_mma.make_fragment_C(pv_mma.partition_shape_C((M, 256)))
        tS = [cute.make_tensor(tmem_ptr + b * CH, acc_s.layout) for b in range(2)]
        tO = cute.make_tensor(tmem_ptr + 2 * CH, acc_o.layout)
        ks = [
            cute.make_tensor(
                cute.recast_ptr(sKV.iterator + st * 2 * CH * 256, k_layout.inner),
                k_layout.outer,
            )
            for st in range(STAGES)
        ]
        vs = [
            cute.make_tensor(
                cute.recast_ptr(
                    sKV.iterator + st * 2 * CH * 256 + CH * 256, v_layout.inner
                ),
                v_layout.outer,
            )
            for st in range(STAGES)
        ]
        tB_k = [
            qk_mma.make_fragment_B(qk_thr.partition_B(x[None, None, 0])) for x in ks
        ]
        tB_v = [
            pv_mma.make_fragment_B(pv_thr.partition_B(x[None, None, 0])) for x in vs
        ]
        NKQ = cute.size(tA_q, mode=[2])
        NKP = cute.size(tA_p, mode=[2])
        if nchunks > 0:
            # QK of chunk 0 reads Q from shared memory (no wait for the TMEM
            # copy); later chunks use the TMEM copy (TS MMA, half the smem
            # traffic).
            ss_thr = qk_ss.get_slice(0)
            tA_qs = qk_ss.make_fragment_A(ss_thr.partition_A(sQ[None, None, 0]))
            tB_k0 = qk_ss.make_fragment_B(ss_thr.partition_B(ks[0][None, None, 0]))
            mbar_wait(bar_s + QF * 8, 0)
            mbar_wait(bar_s + KF * 8, 0)
            if cutlass.const_expr(DEBUG):
                if lane == 0:
                    DBG[cta, 14] = cute.arch.globaltimer()
            for kb in cutlass.range_constexpr(NKQ):
                qk_ss.set(tcgen05.Field.ACCUMULATE, kb != 0)
                cute.gemm(
                    qk_ss, tS[0], tA_qs[None, None, kb], tB_k0[None, None, kb], tS[0]
                )
            umma_commit(sBar.iterator + SF)
            umma_commit(sBar.iterator + KE)
            mbar_wait(bar_s + QT * 8, 0)
            cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")
        for c in cutlass.range(1, nchunks + 1, unroll=1):
            if c < nchunks:
                stage = c % STAGES
                buf = c % 2
                for st in cutlass.range_constexpr(STAGES):
                    if stage == st:
                        mbar_wait(bar_s + (KF + st) * 8, (c // STAGES) & 1)
                        if cutlass.const_expr(DEBUG):
                            if lane == 0 and c < 5:
                                DBG[cta, 14 + c] = cute.arch.globaltimer()
                        for bf in cutlass.range_constexpr(2):
                            if buf == bf:
                                for kb in cutlass.range_constexpr(NKQ):
                                    qk_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                                    cute.gemm(
                                        qk_mma,
                                        tS[bf],
                                        tA_q[None, None, kb],
                                        tB_k[st][None, None, kb],
                                        tS[bf],
                                    )
                                umma_commit(sBar.iterator + SF + bf)
                        umma_commit(sBar.iterator + KE + st)
            if c >= 1:
                pc = c - 1
                mbar_wait(bar_s + PF * 8, pc & 1)
                cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")
                pstage = pc % STAGES
                for st in cutlass.range_constexpr(STAGES):
                    if pstage == st:
                        mbar_wait(bar_s + (VF + st) * 8, (pc // STAGES) & 1)
                        if cutlass.const_expr(DEBUG):
                            if lane == 0 and pc < 5:
                                DBG[cta, 20 + pc] = cute.arch.globaltimer()
                        for kb in cutlass.range_constexpr(NKP):
                            if cutlass.const_expr(kb == 0):
                                pv_mma.set(tcgen05.Field.ACCUMULATE, pc > 0)
                            else:
                                pv_mma.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(
                                pv_mma,
                                tO,
                                tA_p[None, None, kb],
                                tB_v[st][None, None, kb],
                                tO,
                            )
                        umma_commit(sBar.iterator + PD)
                        umma_commit(sBar.iterator + VE + st)
    elif warp % 4 < 3:
        # ---- Softmax warps: row r = (token i, grouped head hh), column part hf.
        quad = warp % 4
        hf = warp // 4
        r = quad * 32 + lane
        i = r // 12
        hh = r - i * 12
        t = t0 + i
        vrow = r < TQ * 12 and t < T
        msk = mask_s + cutlass.min(i, TQ - 1) * (MWP * 4)
        trow = taddr + ((quad * 32) << 16)
        bar_pair = Int32(1) + quad
        NT = 32 * NPART  # threads sharing one row group
        if nchunks > 0:
            # Q row r, dims [64*hf, 64*hf + 64) -> TMEM columns of the A operand.
            mbar_wait(bar_s + QF * 8, 0)
            for qp in cutlass.range_constexpr(4 // NPART):
                blk = hf * (4 // NPART) + qp
                words = []
                for cc in cutlass.range_constexpr(8):
                    words.extend(
                        lds_u32x4(
                            sq_s + blk * (M * 128) + r * 128 + ((cc ^ (r % 8)) << 4)
                        )
                    )
                tmem_st32(trow + QCOL + blk * 32, words)
            cute.arch.inline_ptx("tcgen05.fence::before_thread_sync;")
            mbar_arrive(bar_s + QT * 8)
        if quad < LIVEQ:
            m = Float32(-float("inf"))
            l = Float32(0)  # sum of BF16-rounded probabilities (normalizer)
            e = Float32(0)  # exact sum (LSE)
            for c in cutlass.range(nchunks, unroll=1):
                buf = c % 2
                mbar_wait(bar_s + (SF + buf) * 8, (c // 2) & 1)
                cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")
                if cutlass.const_expr(DEBUG):
                    if tid == 0 and c < 5:
                        DBG[cta, 2 + c] = cute.arch.globaltimer()
                if cutlass.const_expr(CPT == 16):
                    sv = tmem_ld16(trow + buf * CH + hf * CPT)
                else:
                    sv = tmem_ld32(trow + buf * CH + hf * CPT)
                word = Int32(0)
                if vrow:
                    word = lds32(
                        msk + (((ra >> 5) + c * (CH // 32)) + hf * CPT // 32) * 4
                    )
                if cutlass.const_expr(CPT == 16):
                    word = word >> ((hf % 2) * 16)
                ys = [
                    v
                    for j in range(CPT // 2)
                    for v in mul2(sv[2 * j], sv[2 * j + 1], scale_log2, scale_log2)
                ]
                y = [
                    cutlass.select_(
                        ((word >> j) & 1) != 0, ys[j], Float32(-float("inf"))
                    )
                    for j in range(CPT)
                ]
                # Row maximum over the column parts (group barrier, double buffer).
                stsf32(x_s + ((buf * NPART + hf) * M + r) * 4, tree(y, cute.arch.fmax))
                named_barrier(bar_pair, Int32(NT))
                mx = tree(
                    [
                        ldsf32(x_s + ((buf * NPART + k) * M + r) * 4)
                        for k in range(NPART)
                    ],
                    cute.arch.fmax,
                )
                need = mx > m + RESCALE
                corr = Float32(1)
                if need:
                    corr = ex2(m - mx)
                    l = l * corr
                    e = e * corr
                    m = mx
                if c >= 1:
                    # Rare: rescale this thread's O columns that hold earlier chunks.
                    if cute.arch.vote_ballot_sync(need and corr != Float32(0)) != 0:
                        mbar_wait(bar_s + PD * 8, (c - 1) & 1)
                        cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")
                        for piece in cutlass.range_constexpr(OCT // 32):
                            oa = trow + 2 * CH + hf * OCT + piece * 32
                            ov = tmem_ld32(oa)
                            tmem_st32(oa, [x * corr for x in ov])
                nmb = cutlass.select_(m == -float("inf"), Float32(0), Float32(0) - m)
                xs = [
                    v
                    for j in range(CPT // 2)
                    for v in add2(y[2 * j], y[2 * j + 1], nmb, nmb)
                ]
                pv = [ex2(x) for x in xs]
                pw = [pack_bf16(pv[2 * j], pv[2 * j + 1]) for j in range(CPT // 2)]
                e = e + tree2(pv)
                l = l + tree2([v for x in pw for v in (bf16_lo(x), bf16_hi(x))])
                if c >= 1:
                    mbar_wait(bar_s + PD * 8, (c - 1) & 1)
                prow = p_s + r * 128
                for q in cutlass.range_constexpr(CPT // 8):
                    sts_v4(
                        prow + (((hf * (CPT // 8) + q) ^ (r % 8)) << 4),
                        pw[4 * q],
                        pw[4 * q + 1],
                        pw[4 * q + 2],
                        pw[4 * q + 3],
                    )
                cute.arch.inline_ptx("fence.proxy.async.shared::cta;")
                cute.arch.inline_ptx("tcgen05.fence::before_thread_sync;")
                mbar_arrive(bar_s + PF * 8)
                if cutlass.const_expr(DEBUG):
                    if tid == 0 and c < 5:
                        DBG[cta, 8 + c] = cute.arch.globaltimer()

            # ---- Epilogue: combine the NPART parts' sums, normalize this
            # thread's OCT O columns, stage per warp and store coalesced rows.
            stsf32(x_s + ((2 * NPART + hf) * M + r) * 4, l)
            stsf32(x_s + ((3 * NPART + hf) * M + r) * 4, e)
            named_barrier(bar_pair, Int32(NT))
            l = tree(
                [ldsf32(x_s + ((2 * NPART + k) * M + r) * 4) for k in range(NPART)],
                lambda a, b: a + b,
            )
            e = tree(
                [ldsf32(x_s + ((3 * NPART + k) * M + r) * 4) for k in range(NPART)],
                lambda a, b: a + b,
            )
            if nchunks > 0:
                mbar_wait(bar_s + PD * 8, (nchunks - 1) & 1)
                cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")
            if cutlass.const_expr(DEBUG):
                if tid == 0:
                    DBG[cta, 26] = cute.arch.globaltimer()
                    DBG[cta, 28] = Int64(nchunks)
            inv = Float32(0)
            if l > 0:
                inv = rcp(l)
            if vrow and hf == 0:
                lse = Float32(-float("inf"))
                if e > 0:
                    lse = (m + lg2(e)) * LN2
                LSE[g * 12 + hh, t] = lse
            has_o = nchunks > 0
            grow_me = Int32(-1)
            if vrow:
                grow_me = t * HQ + g * 12 + hh
            stage_s = kv_s + sw * (32 * SROW)
            o_g = Int64(O.iterator.toint())
            o32_g = Int64(O32.iterator.toint())
            for piece in cutlass.range_constexpr(OCT // 64):
                if has_o:
                    ld = tmem_ld64(trow + 2 * CH + hf * OCT + piece * 64)
                    for q in cutlass.range_constexpr(16):
                        sts_f32x4(
                            stage_s + lane * SROW + q * 16,
                            *[
                                x
                                for j in range(2)
                                for x in mul2(
                                    ld[4 * q + 2 * j], ld[4 * q + 2 * j + 1], inv, inv
                                )
                            ],
                        )
                else:
                    for q in cutlass.range_constexpr(16):
                        sts_f32x4(
                            stage_s + lane * SROW + q * 16,
                            Float32(0),
                            Float32(0),
                            Float32(0),
                            Float32(0),
                        )
                cute.arch.sync_warp()
                for k in cutlass.range_constexpr(8):
                    rr = k * 4 + lane // 8
                    c8 = lane % 8
                    x0, x1, x2, x3 = lds_f32x4(stage_s + rr * SROW + c8 * 32)
                    x4, x5, x6, x7 = lds_f32x4(stage_s + rr * SROW + c8 * 32 + 16)
                    grow = cute.arch.shuffle_sync(grow_me, rr)
                    if grow >= 0:
                        d = hf * OCT + piece * 64 + c8 * 8
                        off = Int64(grow) * 256 + d
                        cute.arch.inline_ptx(
                            "st.global.v8.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4}, "
                            "{$r5}, {$r6}, {$r7}, {$r8} };",
                            read_only_args=[
                                o32_g + off * 4,
                                x0,
                                x1,
                                x2,
                                x3,
                                x4,
                                x5,
                                x6,
                                x7,
                            ],
                        )
                        cute.arch.inline_ptx(
                            "st.global.v4.b32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                            read_only_args=[
                                o_g + off * 2,
                                pack_bf16(x0, x1),
                                pack_bf16(x2, x3),
                                pack_bf16(x4, x5),
                                pack_bf16(x6, x7),
                            ],
                        )
                cute.arch.sync_warp()
            if cutlass.const_expr(DEBUG):
                if tid == 0:
                    DBG[cta, 27] = cute.arch.globaltimer()
    cute.arch.inline_ptx("tcgen05.fence::before_thread_sync;")
    cute.arch.sync_threads()
    if warp == MMA_WARP:
        cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")
        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, sTaddr.iterator)
        cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLS)


@cute.jit
def launch_tc(
    Q,
    K,
    V,
    SEL,
    LO,
    HI,
    BB,
    TB,
    O,
    O32,
    LSE,
    DBG,
    scale_log2: Float32,
    INDEXED: cutlass.Constexpr,
    TQ: cutlass.Constexpr,
    CH: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    DEBUG: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    tiles = (Q.shape[0] + TQ - 1) // TQ
    q_view = cute.make_tensor(
        Q.iterator,
        cute.make_layout(
            (Q.shape[1], Q.shape[0], 256), stride=(256, Q.shape[1] * 256, 1)
        ),
    )
    q_box = cute.make_composed_layout(
        cute.make_swizzle(3, 4, 3),
        0,
        cute.make_layout((12, TQ, 64), stride=(64, 768, 1)),
    )
    atoms = list(
        cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), q_view, q_box, (12, TQ, 64)
        )
    )
    box = blackwell_helpers.make_smem_layout(OperandMajorMode.K, (CH, 64), BFloat16, 1)
    for X in (K, V):
        view = cute.make_tensor(
            X.iterator,
            cute.make_layout(
                (X.shape[0], 256, X.shape[1]), stride=(X.shape[1] * 256, 1, 256)
            ),
        )
        atoms.extend(
            cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), view, box, (CH, 64, 1)
            )
        )
    qk_op = tcgen05.MmaF16BF16Op(
        BFloat16,
        Float32,
        (M, CH, 16),
        tcgen05.CtaGroup.ONE,
        tcgen05.OperandSource.TMEM,
        OperandMajorMode.K,
        OperandMajorMode.K,
    )
    qk_ss_op = tcgen05.MmaF16BF16Op(
        BFloat16,
        Float32,
        (M, CH, 16),
        tcgen05.CtaGroup.ONE,
        tcgen05.OperandSource.SMEM,
        OperandMajorMode.K,
        OperandMajorMode.K,
    )
    pv_op = tcgen05.MmaF16BF16Op(
        BFloat16,
        Float32,
        (M, 256, 16),
        tcgen05.CtaGroup.ONE,
        tcgen05.OperandSource.SMEM,
        OperandMajorMode.K,
        OperandMajorMode.MN,
    )
    q_layout = blackwell_helpers.make_smem_layout(
        OperandMajorMode.K, (M, 256), BFloat16, 1
    )
    k_layout = blackwell_helpers.make_smem_layout(
        OperandMajorMode.K, (CH, 256), BFloat16, 1
    )
    v_layout = blackwell_helpers.make_smem_layout(
        OperandMajorMode.MN, (256, CH), BFloat16, 1
    )
    p_layout = blackwell_helpers.make_smem_layout(
        OperandMajorMode.K, (M, CH), BFloat16, 1
    )
    tc_kernel(
        Q,
        K,
        V,
        SEL,
        LO,
        HI,
        BB,
        TB,
        O,
        O32,
        LSE,
        DBG,
        *atoms,
        cute.make_tiled_mma(qk_op),
        cute.make_tiled_mma(qk_ss_op),
        cute.make_tiled_mma(pv_op),
        q_layout,
        k_layout,
        v_layout,
        p_layout,
        scale_log2,
        INDEXED,
        TQ,
        CH,
        STAGES,
        DEBUG,
    ).launch(grid=(K.shape[1], tiles, 1), block=(THREADS, 1, 1), stream=stream)


_compiled = {}
_dummy = {}
DEBUG_BUF = [None]  # dev only: int64 [ctas, 32] timeline buffer
EXTRA_OPTIONS = [""]  # dev only: extra compile options


def run_tc(q, k, v, selection, lo, hi, block_base, token_base, scale, indexed, tq):
    output = torch.empty_like(q)
    output32 = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    lse = torch.empty((q.shape[1], q.shape[0]), dtype=torch.float32, device=q.device)
    tensors = (
        q,
        k,
        v,
        selection,
        lo,
        hi,
        block_base,
        token_base,
        output,
        output32,
        lse,
    )
    debug = DEBUG_BUF[0] is not None
    if debug:
        dbg = DEBUG_BUF[0]
    else:
        if q.device.index not in _dummy:
            _dummy[q.device.index] = torch.zeros(
                (1, 32), dtype=torch.int64, device=q.device
            )
        dbg = _dummy[q.device.index]
    tensors = tensors + (dbg,)
    ch, stages = 64, 2
    key = (
        q.device.index,
        indexed,
        debug,
        tq,
        tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in tensors),
    )
    stream = torch.cuda.current_stream(q.device).cuda_stream
    if key not in _compiled:
        views = [from_dlpack(t, assumed_align=16, enable_tvm_ffi=True) for t in tensors]
        _compiled[key] = cute.compile(
            launch_tc,
            *views,
            Float32(scale * LOG2E),
            indexed,
            tq,
            ch,
            stages,
            debug,
            cuda.CUstream(stream),
            options="--enable-tvm-ffi" + EXTRA_OPTIONS[0],
        )
    _compiled[key](*tensors, scale * LOG2E, stream)
    return output, output32, lse
