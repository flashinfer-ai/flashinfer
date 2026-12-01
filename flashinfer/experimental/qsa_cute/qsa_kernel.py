# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Bitmap/indexed QSA in public CuTe DSL: warp-MMA kernel and dispatch.

A CTA owns TQ consecutive query tokens of one KV head.  Each token's 12
grouped heads form one warp-level MMA M=16 tile (rows 12..15 are discarded
duplicates) and NW consumer warps split that token's selected keys.  Dense
K/V chunks of the CTA key range are staged by TMA in a ring of shared-memory
stages (the last warp to release a stage refills it), so the K/V traffic is
shared by all tokens of the tile.  Consumers gather only their selected keys
through per-lane ldmatrix row addresses, keep an FP32 online softmax in the
log2 domain (lazy rescaling), and finally merge the NW partial states through
shared memory and write coalesced BF16/FP32 O plus natural-log LSE.  run()
sends long sequences (and medium ones with two KV heads) to the tcgen05
kernel in qsa_tc.py.
"""

import cutlass
import torch
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, cute
from cutlass.cute.nvgpu import OperandMajorMode, cpasync
from cutlass.cute.runtime import from_dlpack
from cutlass.utils import blackwell_helpers

ROW = 264  # padded shared K/V/Q row in BF16 elements (528 B)
ROWB = ROW * 2
OROW = 264  # padded FP32 partial-output row in floats (1056 B)
OROWB = OROW * 4
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
RESCALE = 8.0  # lazy-rescale threshold in log2 units


@cute.jit
def cp_async16(dst: Int32, src: Int64):
    cute.arch.inline_ptx(
        "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;",
        read_only_args=[dst, src],
    )


@cute.jit
def tma_rows(atom, source, dst_ptr, row0, col0, group, bar_ptr, CH: cutlass.Constexpr):
    """One TMA box: CH key rows x 64 dims (128B-swizzled) of one KV head."""
    tile = cute.local_tile(
        cute.domain_offset((row0, col0, group), source), (CH, 64, 1), (0, 0, 0)
    )
    storage = cute.make_tensor(
        dst_ptr, cute.make_layout((CH, 64, 1), stride=(64, 1, 0))
    )
    target, origin = cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(storage, 0, 3),
        cute.group_modes(tile, 0, 3),
    )
    cute.copy(atom, origin, target, tma_bar_ptr=bar_ptr)


@cute.jit
def issue_chunk(
    K_atom,
    K_tma,
    V_atom,
    V_tma,
    sKV,
    sBar,
    base,
    group,
    ST: cutlass.Constexpr,
    CH: cutlass.Constexpr,
):
    """K and V rows [base, base+CH) of one KV head into stage ST (8 TMA boxes)."""
    for blk in cutlass.range_constexpr(4):
        tma_rows(
            K_atom,
            K_tma,
            sKV.iterator + (ST * 2 * CH * 256 + blk * CH * 64),
            base,
            blk * 64,
            group,
            sBar.iterator + ST,
            CH,
        )
        tma_rows(
            V_atom,
            V_tma,
            sKV.iterator + (ST * 2 * CH * 256 + CH * 256 + blk * CH * 64),
            base,
            blk * 64,
            group,
            sBar.iterator + ST,
            CH,
        )


@cute.jit
def release_chunk(
    r,
    nchunks,
    r0a,
    g,
    lane,
    sDone,
    sBar,
    full_b,
    K_atom,
    K_tma,
    V_atom,
    V_tma,
    sKV,
    NC: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    CH: cutlass.Constexpr,
):
    """This warp is done with chunk r; the last warp refills its stage."""
    stage = r % STAGES
    old_done = Int32(0)
    if lane == 0:
        old_done = cute.arch.atomic_add(
            sDone.iterator + stage, Int32(1), sem="acq_rel", scope="cta"
        )
    old_done = cute.arch.shuffle_sync(old_done, 0)
    nxt = r + STAGES
    if old_done == (r // STAGES) * NC + NC - 1 and nxt < nchunks:
        cute.arch.inline_ptx("fence.proxy.async.shared::cta;")
        if lane == 0:
            mbar_expect(full_b + stage * 8, Int32(2 * CH * 512))
        cute.arch.sync_warp()
        for st in cutlass.range_constexpr(STAGES):
            if stage == st:
                issue_chunk(
                    K_atom, K_tma, V_atom, V_tma, sKV, sBar, r0a + nxt * CH, g, st, CH
                )


@cute.jit
def mbar_init(bar: Int32, count: Int32):
    cute.arch.inline_ptx(
        "mbarrier.init.shared::cta.b64 [{$r0}], {$r1};",
        read_only_args=[bar, count],
    )


@cute.jit
def mbar_expect(bar: Int32, tx: Int32):
    cute.arch.inline_ptx(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};",
        read_only_args=[bar, tx],
    )


@cute.jit
def mbar_arrive(bar: Int32):
    cute.arch.inline_ptx(
        "mbarrier.arrive.shared::cta.b64 _, [{$r0}];",
        read_only_args=[bar],
    )


@cute.jit
def mbar_wait(bar: Int32, parity: Int32):
    cute.arch.inline_ptx(
        "{ .reg .pred p; LAB_WAIT: "
        "mbarrier.try_wait.parity.shared::cta.b64 p, [{$r0}], {$r1}; "
        "@!p bra LAB_WAIT; }",
        read_only_args=[bar, parity],
    )


@cute.jit
def ldsm4(addr: Int32):
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
        write_only_types=[Uint32, Uint32, Uint32, Uint32],
        read_only_args=[addr],
    )


@cute.jit
def ldsm4t(addr: Int32):
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
        write_only_types=[Uint32, Uint32, Uint32, Uint32],
        read_only_args=[addr],
    )


@cute.jit
def lds32(addr: Int32):
    return cute.arch.inline_ptx(
        "ld.shared.b32 {$w0}, [{$r0}];",
        write_only_types=[Int32],
        read_only_args=[addr],
    )


@cute.jit
def ldsf32(addr: Int32):
    return cute.arch.inline_ptx(
        "ld.shared.f32 {$w0}, [{$r0}];",
        write_only_types=[Float32],
        read_only_args=[addr],
    )


@cute.jit
def sts32(addr: Int32, value: Int32):
    cute.arch.inline_ptx(
        "st.shared.b32 [{$r0}], {$r1};",
        read_only_args=[addr, value],
    )


@cute.jit
def stsf32(addr: Int32, value: Float32):
    cute.arch.inline_ptx(
        "st.shared.f32 [{$r0}], {$r1};",
        read_only_args=[addr, value],
    )


@cute.jit
def sts_f32x2(addr: Int32, a: Float32, b: Float32):
    cute.arch.inline_ptx(
        "st.shared.v2.f32 [{$r0}], { {$r1}, {$r2} };",
        read_only_args=[addr, a, b],
    )


@cute.jit
def lds_f32x4(addr: Int32):
    return cute.arch.inline_ptx(
        "ld.shared.v4.f32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
        write_only_types=[Float32, Float32, Float32, Float32],
        read_only_args=[addr],
    )


@cute.jit
def stg_f32x4(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32):
    cute.arch.inline_ptx(
        "st.global.v4.f32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
        read_only_args=[addr, a, b, c, d],
    )


@cute.jit
def stg_bf16x4(addr: Int64, a: Float32, b: Float32, c: Float32, d: Float32):
    lo = cute.arch.inline_ptx(
        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
        write_only_types=[Uint32],
        read_only_args=[a, b],
    )
    hi = cute.arch.inline_ptx(
        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
        write_only_types=[Uint32],
        read_only_args=[c, d],
    )
    cute.arch.inline_ptx(
        "st.global.v2.b32 [{$r0}], { {$r1}, {$r2} };",
        read_only_args=[addr, lo, hi],
    )


@cute.jit
def sts8(addr: Int32, value: Int32):
    cute.arch.inline_ptx(
        "st.shared.u8 [{$r0}], {$r1};",
        read_only_args=[addr, value],
    )


@cute.jit
def lds8(addr: Int32):
    return cute.arch.inline_ptx(
        "ld.shared.u8 {$w0}, [{$r0}];",
        write_only_types=[Int32],
        read_only_args=[addr],
    )


@cute.jit
def red_or(addr: Int32, value: Int32):
    cute.arch.inline_ptx(
        "red.shared.or.b32 [{$r0}], {$r1};",
        read_only_args=[addr, value],
    )


@cute.jit
def msb(x: Int32):
    """Index of the most significant set bit (x != 0)."""
    return cute.arch.inline_ptx(
        "bfind.u32 {$w0}, {$r0};",
        write_only_types=[Int32],
        read_only_args=[x],
    )


@cute.jit
def named_barrier(barrier_id: Int32, threads: Int32):
    cute.arch.inline_ptx(
        "bar.sync {$r0}, {$r1};",
        read_only_args=[barrier_id, threads],
    )


@cute.jit
def ex2(x: Float32):
    return cute.arch.inline_ptx(
        "ex2.approx.ftz.f32 {$w0}, {$r0};",
        write_only_types=[Float32],
        read_only_args=[x],
    )


@cute.jit
def pack_bf16(a: Float32, b: Float32):
    """BF16x2 with a in the low half (round to nearest even)."""
    return cute.arch.inline_ptx(
        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
        write_only_types=[Uint32],
        read_only_args=[a, b],
    )


@cute.jit
def bf16_lo(x: Uint32):
    return cute.arch.inline_ptx(
        "shl.b32 {$w0}, {$r0}, 16;",
        write_only_types=[Float32],
        read_only_args=[x],
    )


@cute.jit
def bf16_hi(x: Uint32):
    return cute.arch.inline_ptx(
        "and.b32 {$w0}, {$r0}, 0xffff0000;",
        write_only_types=[Float32],
        read_only_args=[x],
    )


@cute.jit
def rcp(x: Float32):
    return cute.arch.inline_ptx(
        "rcp.approx.ftz.f32 {$w0}, {$r0};",
        write_only_types=[Float32],
        read_only_args=[x],
    )


@cute.jit
def lg2(x: Float32):
    return cute.arch.inline_ptx(
        "lg2.approx.ftz.f32 {$w0}, {$r0};",
        write_only_types=[Float32],
        read_only_args=[x],
    )


@cute.jit
def quad_max(x: Float32):
    x = cute.arch.fmax(x, cute.arch.shuffle_sync_bfly(x, 1))
    return cute.arch.fmax(x, cute.arch.shuffle_sync_bfly(x, 2))


@cute.jit
def quad_sum(x: Float32):
    x = x + cute.arch.shuffle_sync_bfly(x, 1)
    return x + cute.arch.shuffle_sync_bfly(x, 2)


@cute.kernel
def qsa_kernel(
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
    K_atom,
    K_tma,
    V_atom,
    V_tma,
    scale_log2: Float32,
    INDEXED: cutlass.Constexpr,
    TQ: cutlass.Constexpr,
    NW: cutlass.Constexpr,
    CH: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    DEBUG: cutlass.Constexpr,
):
    T = Q.shape[0]
    HQ = Q.shape[1]
    MW = (T + 31) // 32
    MWP = MW + CH // 32 + 1
    NC = TQ * NW  # consumer warps
    LISTN = CH + 32
    WID = SEL.shape[1]
    # KV head is the fastest grid dimension, so the heaviest (last) tiles of
    # every head are dispatched first (longest-processing-time order).
    g, tile_raw, _ = cute.arch.block_idx()
    tile = cute.arch.grid_dim()[1] - 1 - tile_raw
    tid = cute.arch.thread_idx()[0]
    lane = tid % 32
    warp = tid // 32
    # Consumer warp cw -> token slot w = cw % TQ, key split k = cw // TQ.
    w = warp % TQ
    ksplit = warp // TQ
    t = tile * TQ + w
    live = t < T

    allocator = cutlass.utils.SmemAllocator()
    sQ = allocator.allocate_tensor(
        BFloat16, cute.make_layout(TQ * 12 * ROW), byte_alignment=128
    )
    KV_ELEMS = STAGES * CH * 256 * 2  # [stage][K|V][4 dim blocks][CH rows x 64]
    PART_ELEMS = NC * 12 * OROW * 2  # FP32 partials reuse the K/V storage
    sKV = allocator.allocate_tensor(
        BFloat16,
        cute.make_layout(max(PART_ELEMS, KV_ELEMS)),
        byte_alignment=1024,
    )
    sMask = allocator.allocate_tensor(
        Int32, cute.make_layout(TQ * MWP), byte_alignment=16
    )
    sList = allocator.allocate_tensor(
        Int32, cute.make_layout(NC * LISTN), byte_alignment=16
    )
    sRange = allocator.allocate_tensor(
        Int32, cute.make_layout(2 * TQ), byte_alignment=16
    )
    sStat = allocator.allocate_tensor(
        Float32, cute.make_layout(NC * 3 * 16), byte_alignment=16
    )
    sBar = allocator.allocate_tensor(
        Int64, cute.make_layout(2 * STAGES + 1), byte_alignment=16
    )
    sDone = allocator.allocate_tensor(
        Int32, cute.make_layout(STAGES), byte_alignment=16
    )
    NBP = 4 if INDEXED else (SEL.shape[1] + 15) // 16 * 16
    sSelRow = allocator.allocate_tensor(
        Int32, cute.make_layout(TQ * NBP // 4), byte_alignment=16
    )
    selrow_s = Int32(sSelRow.iterator.toint()) + w * NBP

    q_s = Int32(sQ.iterator.toint())
    kv_s = Int32(sKV.iterator.toint())
    mask_s = Int32(sMask.iterator.toint()) + w * (MWP * 4)
    list_s = Int32(sList.iterator.toint()) + warp * (LISTN * 4)
    stat_s = Int32(sStat.iterator.toint())
    bar_s = Int32(sBar.iterator.toint())
    full_b = bar_s

    q_g = Int64(Q.iterator.toint())

    cta = tile_raw * cute.arch.grid_dim()[0] + g
    if cutlass.const_expr(DEBUG):
        if tid == 0:
            DBG[cta, 0] = cute.arch.globaltimer()

    # ---- Issuer warp: barriers, then the first K/V chunks as early as the key
    # range is known.  T <= CH: one chunk holds every key, so it is requested
    # before any metadata arrives.  Bitmap: keys lie in [lo, hi], so the range
    # needs only the row bounds, not the selection masks.
    ISSUER = TQ if NW > 1 else 0
    SINGLE = T <= CH
    EARLY = 1  # bitmap chunks requested before the masks are built
    if warp == ISSUER:
        if lane == 0:
            for st in cutlass.range_constexpr(STAGES):
                mbar_init(full_b + st * 8, Int32(1))
            cute.arch.inline_ptx("fence.mbarrier_init.release.cluster;")
        if lane < STAGES:
            sDone[lane] = Int32(0)
        cpasync.prefetch_descriptor(K_atom)
        cpasync.prefetch_descriptor(V_atom)
        cute.arch.sync_warp()
        if cutlass.const_expr(SINGLE):
            if lane == 0:
                mbar_expect(full_b, Int32(2 * CH * 512))
            cute.arch.sync_warp()
            issue_chunk(K_atom, K_tma, V_atom, V_tma, sKV, sBar, Int32(0), g, 0, CH)
        elif cutlass.const_expr(not INDEXED):
            tt = tile * TQ + lane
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
            if lane == 0:
                sRange[0] = a
                sRange[1] = b
            ra = a & Int32(~31)
            nc0 = Int32(0)
            if b >= a:
                nc0 = (b - ra) // CH + 1
            for st in cutlass.range_constexpr(EARLY):
                if st < nc0:
                    if lane == 0:
                        mbar_expect(full_b + st * 8, Int32(2 * CH * 512))
                    cute.arch.sync_warp()
                    issue_chunk(
                        K_atom, K_tma, V_atom, V_tma, sKV, sBar, ra + st * CH, g, st, CH
                    )
    if live:
        for i in cutlass.range_constexpr((12 + NW - 1) // NW):
            h = i * NW + ksplit
            if h < 12:
                src = q_g + (Int64(t) * HQ + g * 12 + h) * 512 + lane * 16
                cp_async16(q_s + (w * 12 + h) * ROWB + lane * 16, src)
    cute.arch.cp_async_commit_group()

    # ---- Selection bitmask of each token over absolute key positions [0, T).
    if ksplit == 0:
        for i in cutlass.range_constexpr((MWP + 31) // 32):
            if i * 32 + lane < MWP:
                sts32(mask_s + (i * 32 + lane) * 4, Int32(0))
        cute.arch.sync_warp()
        if live:
            if cutlass.const_expr(INDEXED):
                for i in cutlass.range_constexpr((WID + 31) // 32):
                    j = i * 32 + lane
                    if j < WID:
                        idx = SEL[t, j]
                        if idx >= 0 and idx < T:
                            red_or(mask_s + (idx >> 5) * 4, Int32(1) << (idx & 31))
            else:
                NB = SEL.shape[1]
                # The whole selection row is fetched with the row metadata (no
                # dependency), so the block lookups below hit shared memory.
                rowv = cute.make_rmem_tensor(((NB + 31) // 32,), Int32)
                for i in cutlass.range_constexpr((NB + 31) // 32):
                    j = i * 32 + lane
                    rowv[i] = Int32(0)
                    if j < NB:
                        rowv[i] = Int32(SEL[t, j])
                lo = LO[t]
                hi = HI[t]
                bb = BB[t]
                tb = TB[t]
                for i in cutlass.range_constexpr((NB + 31) // 32):
                    j = i * 32 + lane
                    if j < NB:
                        sts8(selrow_s + j, rowv[i])
                cute.arch.sync_warp()
                s_lo = cutlass.max(lo, 0)
                s_hi = cutlass.min(hi, T - 1)
                for wi in cutlass.range_constexpr(MW):
                    s = wi * 32 + lane
                    blk = bb + ((s - tb) >> 2)
                    blk = cutlass.min(cutlass.max(blk, 0), NB - 1)
                    word = cute.arch.vote_ballot_sync(
                        lds8(selrow_s + blk) != 0 and s >= s_lo and s <= s_hi
                    )
                    if lane == 0:
                        sts32(mask_s + wi * 4, word)
        cute.arch.sync_warp()
        if cutlass.const_expr(INDEXED and not SINGLE):
            wv = Int32(0)
            if lane < MW:
                wv = lds32(mask_s + lane * 4)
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
                sRange[w] = first
                sRange[TQ + w] = last
    cute.arch.cp_async_wait_group(0)
    cute.arch.sync_threads()
    if cutlass.const_expr(DEBUG):
        if tid == 0:
            DBG[cta, 1] = cute.arch.globaltimer()
    r0 = Int32(0)
    r1 = Int32(0)
    if cutlass.const_expr(not SINGLE):
        r0 = sRange[0]
        r1 = sRange[1]
        if cutlass.const_expr(INDEXED):
            r1 = sRange[TQ]
            for i in cutlass.range_constexpr(1, TQ):
                r0 = cutlass.min(r0, sRange[i])
                r1 = cutlass.max(r1, sRange[TQ + i])
    r0a = r0 & Int32(~31)
    nchunks = Int32(0)
    if r1 >= r0:
        nchunks = (r1 - r0a) // CH + 1

    # ---- Remaining initial chunks once the range is known everywhere
    # (indexed: all STAGES; bitmap: those after the EARLY ones).
    if warp == ISSUER and not SINGLE:
        for st in cutlass.range_constexpr(0 if INDEXED else EARLY, STAGES):
            if st < nchunks:
                if lane == 0:
                    mbar_expect(full_b + st * 8, Int32(2 * CH * 512))
                cute.arch.sync_warp()
                issue_chunk(
                    K_atom, K_tma, V_atom, V_tma, sKV, sBar, r0a + st * CH, g, st, CH
                )
    if True:
        # ---- Consumers.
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
        qa_s = q_s + w * (12 * ROWB) + ahead * ROWB + (lane // 16) * 16
        k_lane = (lane // 16) * 8 + (lane % 8)
        v_lane = ((lane // 8) % 2) * 8 + (lane % 8)
        k_half = (lane // 8) % 2
        v_half = lane // 16
        col0 = (lane % 4) * 2

        # List entries are byte offsets (from kv_s) of the selected K rows.
        for c in cutlass.range(nchunks, unroll=1):
            stage = c % STAGES
            mbar_wait(full_b + stage * 8, (c // STAGES) & 1)
            if cutlass.const_expr(DEBUG):
                if tid == 0 and c < 8:
                    DBG[cta, 8 + c] = cute.arch.globaltimer()
            if live:
                base = r0a + c * CH
                wbase = base >> 5
                stage_off = stage * (2 * CH * 512)
                count = Int32(0)
                for i in cutlass.range_constexpr(CH // 32):
                    word = lds32(mask_s + (wbase + i) * 4)
                    below = word & ((Int32(1) << lane) - 1)
                    pos = count + cute.arch.popc(below)
                    if ((word >> lane) & 1) != 0:
                        sts32(
                            list_s + pos * 4, stage_off + (Int32(i * 32) + lane) * 128
                        )
                    count = count + cute.arch.popc(word)
                cute.arch.sync_warp()
                nsteps = (count + 15) >> 4
                first_step = (ksplit + c) % NW
                for step in cutlass.range(first_step, nsteps, NW, unroll=1):
                    jk = step * 16 + k_lane
                    jv = step * 16 + v_lane
                    ok_ = lds32(list_s + jk * 4)
                    ov_ = lds32(list_s + jv * 4)
                    ok_ = cutlass.select_(jk < count, ok_, stage_off)
                    ov_ = cutlass.select_(jv < count, ov_, stage_off)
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
                    nvalid = count - step * 16
                    if nvalid < 16:
                        for e in cutlass.range_constexpr(8):
                            col = col0 + (e % 2) + (e // 4) * 8
                            y[e] = cutlass.select_(
                                col < nvalid, y[e], Float32(-float("inf"))
                            )
                    mx0 = cute.arch.fmax(
                        cute.arch.fmax(y[0], y[1]), cute.arch.fmax(y[4], y[5])
                    )
                    mx1 = cute.arch.fmax(
                        cute.arch.fmax(y[2], y[3]), cute.arch.fmax(y[6], y[7])
                    )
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
            release_chunk(
                c,
                nchunks,
                r0a,
                g,
                lane,
                sDone,
                sBar,
                full_b,
                K_atom,
                K_tma,
                V_atom,
                V_tma,
                sKV,
                NC,
                STAGES,
                CH,
            )

        # ---- Merge the NW partial states through shared memory.
        if cutlass.const_expr(DEBUG):
            if tid == 0:
                DBG[cta, 2] = cute.arch.globaltimer()
                DBG[cta, 7] = Int64(nchunks)
        l0 = quad_sum(l0)
        l1 = quad_sum(l1)
        e0 = quad_sum(e0)
        e1 = quad_sum(e1)
        h0 = lane // 4
        h1 = h0 + 8
        # Every consumer has waited on every full barrier, so after this
        # barrier no warp reads K/V storage any more and it can hold partials.
        named_barrier(Int32(1), Int32(NC * 32))
        part_s = kv_s + warp * (12 * OROWB)
        if lane % 4 == 0:
            stsf32(stat_s + (warp * 48 + h0) * 4, m0)
            stsf32(stat_s + (warp * 48 + 16 + h0) * 4, l0)
            stsf32(stat_s + (warp * 48 + 32 + h0) * 4, e0)
            if h1 < 12:
                stsf32(stat_s + (warp * 48 + h1) * 4, m1)
                stsf32(stat_s + (warp * 48 + 16 + h1) * 4, l1)
                stsf32(stat_s + (warp * 48 + 32 + h1) * 4, e1)
        for j in cutlass.range_constexpr(32):
            d = j * 8 + (lane % 4) * 2
            sts_f32x2(part_s + h0 * OROWB + d * 4, acc[j, 0], acc[j, 1])
            if h1 < 12:
                sts_f32x2(part_s + h1 * OROWB + d * 4, acc[j, 2], acc[j, 3])
        named_barrier(Int32(1), Int32(NC * 32))
        if cutlass.const_expr(DEBUG):
            if tid == 0:
                DBG[cta, 3] = cute.arch.globaltimer()
        if live:
            # Lane h < 12 derives the merge weights of row h once.
            hh = cutlass.min(lane, Int32(11))
            mk = cute.make_rmem_tensor((NW,), Float32)
            mm = Float32(-float("inf"))
            for k in cutlass.range_constexpr(NW):
                mk[k] = ldsf32(stat_s + ((k * TQ + w) * 48 + hh) * 4)
                mm = cute.arch.fmax(mm, mk[k])
            base_m = cutlass.select_(mm == -float("inf"), Float32(0), mm)
            tot = Float32(0)
            tot_exact = Float32(0)
            for k in cutlass.range_constexpr(NW):
                mk[k] = ex2(mk[k] - base_m)
                tot = tot + mk[k] * ldsf32(stat_s + ((k * TQ + w) * 48 + 16 + hh) * 4)
                tot_exact = tot_exact + mk[k] * ldsf32(
                    stat_s + ((k * TQ + w) * 48 + 32 + hh) * 4
                )
            inv = Float32(0)
            if tot > 0:
                inv = rcp(tot)
            for k in cutlass.range_constexpr(NW):
                mk[k] = mk[k] * inv
            if ksplit == 0 and lane < 12:
                lse = Float32(-float("inf"))
                if tot > 0:
                    lse = (mm + lg2(tot_exact)) * LN2
                LSE[g * 12 + lane, t] = lse
            # Warp (w, ksplit) writes dims [ksplit*DW, (ksplit+1)*DW) of 12 rows.
            DW = 256 // NW
            VPR = DW // 4  # float4 vectors per row in this slice
            o_g = Int64(O.iterator.toint())
            o32_g = Int64(O32.iterator.toint())
            row_g = Int64(t) * HQ + g * 12
            for it in cutlass.range_constexpr((12 * VPR + 31) // 32):
                v = it * 32 + lane
                h = v // VPR
                d = ksplit * DW + (v % VPR) * 4
                wk = cute.make_rmem_tensor((NW,), Float32)
                for k in cutlass.range_constexpr(NW):
                    wk[k] = cute.arch.shuffle_sync(mk[k], cutlass.min(h, Int32(11)))
                if v < 12 * VPR:
                    o0 = Float32(0)
                    o1 = Float32(0)
                    o2 = Float32(0)
                    o3 = Float32(0)
                    for k in cutlass.range_constexpr(NW):
                        x0, x1, x2, x3 = lds_f32x4(
                            kv_s + (k * TQ + w) * (12 * OROWB) + h * OROWB + d * 4
                        )
                        o0 = o0 + wk[k] * x0
                        o1 = o1 + wk[k] * x1
                        o2 = o2 + wk[k] * x2
                        o3 = o3 + wk[k] * x3
                    row = row_g + h
                    stg_f32x4(o32_g + (row * 256 + d) * 4, o0, o1, o2, o3)
                    stg_bf16x4(o_g + (row * 256 + d) * 2, o0, o1, o2, o3)
        if cutlass.const_expr(DEBUG):
            if tid == 0:
                DBG[cta, 4] = cute.arch.globaltimer()


@cute.jit
def launch(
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
    NW: cutlass.Constexpr,
    CH: cutlass.Constexpr,
    STAGES: cutlass.Constexpr,
    DEBUG: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    tiles = (Q.shape[0] + TQ - 1) // TQ
    box = blackwell_helpers.make_smem_layout(OperandMajorMode.K, (CH, 64), BFloat16, 1)
    atoms = []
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
    qsa_kernel(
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
        scale_log2,
        INDEXED,
        TQ,
        NW,
        CH,
        STAGES,
        DEBUG,
    ).launch(grid=(K.shape[1], tiles, 1), block=(TQ * NW * 32, 1, 1), stream=stream)


_compiled = {}
_dummy = {}
DEBUG_BUF = [None]  # dev only: int64 [ctas, 32] timeline buffer
EXTRA_OPTIONS = [""]  # dev only: extra compile options

CONFIG: dict = {}  # dev override: {"TQ":..,"NW":..,"CH":..,"STAGES":..}


def config(tokens, kv_heads, sms=148):
    """Launch shape from tensor shapes only (never from selection values).

    Measured on B300 (cold L2): for T <= 64 one chunk covers every key and one
    token per CTA maximizes parallelism; for T <= 256 the smallest tile whose
    CTA count fits one wave wins; long ranges (and two KV heads above 64
    tokens) use the tcgen05 kernel.
    """
    if tokens <= 64:
        cfg = {"TQ": 1, "NW": 2, "CH": 64, "STAGES": 1}
    elif tokens <= 256:
        # Smallest tile whose CTA count still fits one wave of SMs.
        tq = 4
        for cand in (2, 3, 4):
            if (tokens + cand - 1) // cand * kv_heads <= sms:
                tq = cand
                break
        cfg = {"TQ": tq, "NW": 2, "CH": 64, "STAGES": 3}
        if kv_heads >= 2:
            # Two KV heads: the tcgen05 kernel with the same tile is faster.
            cfg = {"TC": 1, "TQ": tq}
    else:
        # Long ranges: tcgen05 kernel (solution/qsa_tc.py) with the smallest
        # tile of four to eight tokens (at most 96 MMA rows) whose CTA count
        # fits one wave.
        tq = 4
        while (tokens + tq - 1) // tq * kv_heads > sms and tq < 8:
            tq += 1
        cfg = {"TC": 1, "TQ": tq}
    cfg.update(CONFIG)
    return cfg


def run(q, k, v, selection, lo, hi, block_base, token_base, scale, indexed):
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    cfg = config(q.shape[0], k.shape[1], sms)
    if cfg.get("TC"):
        from .qsa_tc import run_tc

        return run_tc(
            q,
            k,
            v,
            selection,
            lo,
            hi,
            block_base,
            token_base,
            scale,
            indexed,
            cfg["TQ"],
        )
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
    tq, nw, ch, stages = cfg["TQ"], cfg["NW"], cfg["CH"], cfg["STAGES"]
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
    key = (
        q.device.index,
        indexed,
        debug,
        tq,
        nw,
        ch,
        stages,
        tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in tensors),
    )
    stream = torch.cuda.current_stream(q.device).cuda_stream
    if key not in _compiled:
        views = [from_dlpack(t, assumed_align=16, enable_tvm_ffi=True) for t in tensors]
        _compiled[key] = cute.compile(
            launch,
            *views,
            Float32(scale * LOG2E),
            indexed,
            tq,
            nw,
            ch,
            stages,
            debug,
            cuda.CUstream(stream),
            options="--enable-tvm-ffi" + EXTRA_OPTIONS[0],
        )
    _compiled[key](*tensors, scale * LOG2E, stream)
    return output, output32, lse
