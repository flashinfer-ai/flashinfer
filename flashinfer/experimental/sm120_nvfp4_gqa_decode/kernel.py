# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL kernels of the SM120 decode attention over a page-interleaved NVFP4 KV cache.

Shapes: BF16 query ``[B * T, 32, 128]``, two KV heads, 64-token pages, ``T`` query tokens per
request (1 to 16). Query token ``j`` of request ``b`` sees keys ``0 .. seq_lens[b] - T + j``.

Page. One page is 18,432 contiguous bytes: K data (64 tokens x 2 heads x 64 B), K scales
(64 x 2 x 8 B), V data, V scales. The two TMA fetches of a page therefore cover one KV head's
K and V bytes, and the kernel never reads outside the page a block-table entry names.

Work split. A unit is one (KV head, request) pair with ``ceil(seq_lens[b] / 64)`` pages. All pages
of all units form one line of steps, cut into equal shares, one CTA per SM. The shares are computed
on the device from ``seq_lens``, so a captured CUDA graph follows changed lengths. A unit inside
one share is finished in place. A unit cut by a share boundary leaves partial states (unnormalised
output, row max, row sum) in the workspace, which the merge kernel combines in a fixed order. There
are no atomics, so repeated runs give identical bits.

Early launch. The split kernel allows the merge kernel to launch as soon as all split CTAs run, and
the merge kernel waits for the end of the split kernel before it reads any partial state.

Split kernel, 8 warps. Each warp multiplies the tiles of up to two query tokens (16 query heads x
64 keys); tokens left over when ``T % 4 != 0`` are cut by keys so that the four SM sub-partitions
stay level. Each page passes through three stages:

1. one thread issues the TMA fetch of the raw 4-bit bytes two pages ahead;
2. one page ahead, warps unpack the bytes to BF16 with byte permutes and one packed FMA per two
   values (exact: E2M1 x E4M3 fits in BF16);
3. S = Q K^T and O += P V on the BF16 tensor cores, with an online softmax between them.

Warps ``w`` and ``w + 4`` share an SM sub-partition. The unpack plan (``SplitConfig``) gives the
unpacking to the warp with less to multiply, so one warp uses the ALUs while the other uses the
tensor cores.
"""

import functools
import math
from dataclasses import dataclass

import cutlass
import cutlass._mlir.dialects.cute as _cute_ir
import cutlass._mlir.dialects.cute_nvgpu as _cute_nvgpu_ir
import cutlass.cute as cute
import torch
from cutlass import AddressSpace
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import T as _IR_T
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.memory import SmemAllocator

HQ, HKV, D, PAGE = 32, 2, 128, 64
G = HQ // HKV  # query heads per KV head = rows of one MMA tile
NUM_WARPS = 8
NUM_THREADS = 32 * NUM_WARPS
SLOTS = 2  # query-token tiles per warp
MAX_T = NUM_WARPS * SLOTS
MAX_B = NUM_THREADS  # the on-device page prefix sum holds one request per thread
DPAD = (
    D + 8
)  # shared-memory row pitch of K / V in elements (272 B: conflict-free ldmatrix)
SCALE_LOG2 = (
    1.0 / math.sqrt(D)
) * 1.4426950408889634  # exp(x / sqrt(D)) = 2^(x * SCALE_LOG2)
NEG_INF = float("-inf")
# Start of a running row max: finite, so a page whose scores are all -inf gives weight 0, not NaN.
MAX_START = -3.4028234663852886e38
NOV = G * D // 32  # output values per lane of one tile
SCR_W = (
    NOV + 4
)  # piece-merge record per warp and lane: output values, 2 row maxima, 2 row sums
MERGE_VEC = 8  # merge kernel: consecutive dims of one row per thread
MERGE_PARTS = 4  # merge kernel: parts whose loads are issued together
MERGE_ONCE = 4  # merge kernel: a team with up to this many such steps keeps all its parts in registers
STAGES = 2  # unpacked BF16 K / V stages
RAW_BUFS = 2  # raw (TMA) staging buffers
RAW_BYTES = 10240  # one raw buffer: data [K, V][64][64 B], scales [K, V][64][16 B]
RAW_WORDS = RAW_BYTES // 4
RAW_SCALE = 8192  # byte offset of the scales in a raw buffer
PAGE_BYTES = 18432
OFF_K_DATA, OFF_K_SCALE, OFF_V_DATA, OFF_V_SCALE = 0, 8192, 9216, 17408


def _s32(x):
    """A 32-bit pattern as a signed Python int."""
    return x - (1 << 32) if x >= (1 << 31) else x


# Byte tables: code -> 2 * x (0 for negative codes) and code & 7 -> 64 - x, with x = 2 |v|.
TP_LO, TP_HI = 0x06040200, 0x18100C08
TN_LO, TN_HI = 0x3D3E3F40, 0x34383A3C
# BF16 high byte 0x43: the number 128 + (low byte).
C43 = 0x43434343
# (scale byte, its sign replicated) twice, then sign, exponent and mantissa in BF16 position.
SC_SEL = 0x8080
SC_MASK = _s32(0x87F087F0)
# BF16 pairs: 2^119, -96 * 2^120, -0.
BF2_2P119 = 0x7B007B00
BF2_M96P120 = _s32(0xFEC0FEC0)
BF2_NEG0 = _s32(0x80008000)


@dsl_user_op
def _prmt(a, b, sel, *, loc=None, ip=None):
    """``prmt.b32``: pick four bytes of {b, a} by the nibbles of sel; bit 3 of a nibble replicates the sign."""
    return cutlass.Int32(
        llvm.inline_asm(
            _IR_T.i32(),
            [
                cutlass.Int32(a).ir_value(loc=loc, ip=ip),
                cutlass.Int32(b).ir_value(loc=loc, ip=ip),
                cutlass.Int32(sel).ir_value(loc=loc, ip=ip),
            ],
            "prmt.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _fma_bf16x2(a, b, c, *, loc=None, ip=None):
    """``fma.rn.bf16x2`` on raw 32-bit words (BF16 subnormals kept)."""
    return cutlass.Int32(
        llvm.inline_asm(
            _IR_T.i32(),
            [
                cutlass.Int32(a).ir_value(loc=loc, ip=ip),
                cutlass.Int32(b).ir_value(loc=loc, ip=ip),
                cutlass.Int32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.bf16x2 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _warp_same2(a0, b0, a1, b1, *, loc=None, ip=None):
    """1 if a0 == b0 and a1 == b1 on every lane of the warp, else 0."""
    return cutlass.Int32(
        llvm.inline_asm(
            _IR_T.i32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (a0, b0, a1, b1)],
            "{\n\t.reg .pred p, q, r;\n\tsetp.eq.f32 p, $1, $2;\n\tsetp.eq.f32 q, $3, $4;\n\tand.pred p, p, q;\n\t"
            "vote.sync.all.pred r, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, r;\n\t}",
            "=r,f,f,f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _asm(ins, txt, cons, loc, ip):
    llvm.inline_asm(
        None,
        [
            x.ir_value(loc=loc, ip=ip)
            if isinstance(x, cutlass.Int64)
            else cutlass.Int32(x).ir_value(loc=loc, ip=ip)
            for x in ins
        ],
        txt,
        cons,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_init(bar, count, *, loc=None, ip=None):
    _asm(
        [bar, count],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _mbar_fence_init(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.mbarrier_init.release.cluster;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_proxy_async(*, loc=None, ip=None):
    """Order earlier shared-memory accesses of this CTA before the next TMA write."""
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.shared::cta;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_expect_tx(bar, nbytes, *, loc=None, ip=None):
    _asm(
        [bar, nbytes],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _mbar_wait(bar, parity, *, loc=None, ip=None):
    """Suspend until phase ``parity`` of the mbarrier at shared address ``bar`` has completed."""
    _asm(
        [bar, parity],
        "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [$0], $1;\n\t@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _mbar_arrive(bar, *, loc=None, ip=None):
    """Arrive with release semantics: the thread's earlier shared-memory accesses come first."""
    _asm([bar], "mbarrier.arrive.shared::cta.b64 _, [$0];", "r,~{memory}", loc, ip)


@dsl_user_op
def _mbar_poll(bar, parity, *, loc=None, ip=None):
    """Like ``_mbar_wait`` but without suspending: ``try_wait`` was measured to oversleep on SM120."""
    _asm(
        [bar, parity],
        "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
        "mbarrier.test_wait.parity.shared::cta.b64 P1, [$0], $1;\n\t@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _tma_load_4d(dst, desc, c0, c1, c2, c3, bar, *, loc=None, ip=None):
    """TMA copy into this CTA's shared memory, counted in bytes on the mbarrier at ``bar``."""
    _asm(
        [dst, desc, c0, c1, c2, c3, bar],
        "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes [$0], [$1, {$2, $3, $4, $5}], [$6];",
        "r,l,r,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def _desc_addr(atom, *, loc=None, ip=None):
    """Generic address of a TMA atom's descriptor."""
    ty = _cute_ir.PtrType.get(
        _cute_nvgpu_ir.TmaDescriptorTiledType.get(), AddressSpace.generic, 64
    )
    ex = _cute_nvgpu_ir.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    ptr = _cute_nvgpu_ir.get_tma_desc_addr(ty, ex, loc=loc, ip=ip)
    if hasattr(ptr, "toint"):
        return ptr.toint(loc=loc, ip=ip)
    return cutlass.Int64(_cute_ir.ptrtoint(_IR_T.i64(), ptr, loc=loc, ip=ip))


def _plan_sites(plan):
    """Expand an unpack plan into job groups per site.

    Site 0 holds all jobs of a warp class (used by the prologue); sites 1 to 3 hold the jobs before,
    between and after the multiplies. The classes are 0 (warps 0 to 3) and 1 (warps 4 to 7). A group
    is (class mask, jobs, jx bits, natural): a job is 0 (K rows) or 1 (V rows), or None if bit ``c``
    of ``jx bits`` names it for class ``c``; ``natural`` marks jobs whose rows are the warp's own.
    """
    low, high = plan
    assert sum(low) + sum(high) == 2, plan
    sites = []
    for site in range(4):
        groups = {}
        for c, cls in enumerate(plan):
            first = 0 if c == 0 else sum(low)
            if site == 0:
                jobs = tuple(range(first, first + sum(cls)))
            else:
                start = first + sum(cls[: site - 1])
                jobs = tuple(range(start, start + cls[site - 1]))
            if jobs:
                groups[jobs] = groups.get(jobs, 0) | (1 << c)
        ent = [(m, jobs, -1) for jobs, m in sorted(groups.items())]
        if len(ent) > 1 and all(len(jobs) == 1 for _, jobs, _ in ent):
            # Both classes unpack here, one job each: one group whose job depends on the class.
            jxb = sum(m for m, jobs, _ in ent if jobs[0] == 1)
            ent = [(sum(m for m, _, _ in ent), (None,), jxb)]
        out = []
        for m, jobs, jxb in ent:
            classes = [c for c in range(2) if m >> c & 1]
            nat = tuple(
                all(((jxb >> c & 1) if j is None else j) == c for c in classes)
                for j in jobs
            )
            out.append((m, jobs, jxb, nat))
        sites.append(tuple(out))
    return tuple(sites)


# Unpack plans: (low warp, high warp), each (jobs before the multiply, between its two tiles, after).
# A sub-partition has two unpack jobs per page: 16 rows of K and 16 rows of V.
SHARED_PLAN = (
    (1, 0, 0),
    (0, 0, 1),
)  # one job each, the low warp first and the high warp last
LOW_WARP_PLAN = ((2, 0, 0), (0, 0, 0))
HIGH_WARP_PLAN = ((0, 0, 0), (0, 2, 0))


@dataclass(frozen=True)
class SplitConfig:
    """Trace-time choices of one split-kernel build, a function of T alone."""

    plan: tuple
    # True: stages are handed over with FULL / EMPTY mbarriers. False: one CTA barrier per page.
    stage_mbarriers: bool

    @property
    def sites(self):
        return _plan_sites(self.plan)

    @property
    def issuer_warp(self):
        # The TMA-issuing thread belongs to a warp with less multiply work.
        return NUM_WARPS // 2 if self.plan == HIGH_WARP_PLAN else 0


# Fastest measured plan and hand-over per T on an RTX PRO 6000 Blackwell Server Edition. At T = 4
# the high warps have nothing to multiply, and polling mbarriers slows their partners down.
_LOW = SplitConfig(LOW_WARP_PLAN, True)
_HIGH = SplitConfig(HIGH_WARP_PLAN, True)
_SHARED = SplitConfig(SHARED_PLAN, True)
SPLIT_CONFIGS = {t: _LOW for t in range(1, MAX_T + 1)}
SPLIT_CONFIGS.update({4: SplitConfig(HIGH_WARP_PLAN, False), 5: _HIGH, 6: _HIGH})
SPLIT_CONFIGS.update({12: _SHARED, 13: _SHARED})


def _rowmax(acc_S):
    """Max of each of the fragment's two rows (bit 1 of the index is the row), as a pairwise tree."""
    rows = ([], [])
    for i in range(cute.size(acc_S)):
        rows[(i >> 1) & 1].append(acc_S[i])
    out = []
    for vals in rows:
        while len(vals) > 1:
            vals = [
                cute.arch.fmax(vals[k], vals[k + 1]) for k in range(0, len(vals) - 1, 2)
            ] + ([vals[-1]] if len(vals) % 2 else [])
        out.append(vals[0])
    return out[0], out[1]


@cute.jit
def _page_prefix(
    mSL: cute.Tensor,
    B: cutlass.Int32,
    sIncl: cute.Tensor,
    sWarp: cute.Tensor,
    tidx: cutlass.Int32,
):
    """``sIncl[i]`` = pages of requests 0..i, from ``seq_lens``. Barrier before reading it."""
    warp = tidx // 32
    lane = tidx % 32
    npg = cutlass.Int32(0)
    if tidx < B:
        npg = (mSL[tidx] - 1) // PAGE + 1
    x = npg
    for k in cutlass.range_constexpr(5):
        y = cute.arch.shuffle_sync_up(x, 1 << k)
        if lane >= (1 << k):
            x = x + y
    if lane == 31:
        sWarp[warp] = x
    cute.arch.barrier()
    add = cutlass.Int32(0)
    for w in cutlass.range_constexpr(NUM_WARPS):
        if w < warp:
            add = add + sWarp[w]
    sIncl[tidx] = x + add


@cute.jit
def _share_start(
    c: cutlass.Int32, W: cutlass.Int32, NC: cutlass.Int32
) -> cutlass.Int32:
    """First step of CTA c's share: floor(c * W / NC)."""
    return cutlass.Int32((cutlass.Int64(c) * cutlass.Int64(W)) // cutlass.Int64(NC))


@cute.jit
def _unit_of(
    x: cutlass.Int32, S: cutlass.Int32, B: cutlass.Int32, sIncl: cute.Tensor
) -> cutlass.Int32:
    """Unit (g * B + b) that holds step x."""
    g = cutlass.Int32(0)
    r = x
    if x >= S:
        g = cutlass.Int32(1)
        r = x - S
    lo = cutlass.Int32(0)
    hi = B - 1
    for _ in cutlass.range_constexpr(8):
        mid = (lo + hi) // 2
        if sIncl[mid] > r:
            hi = mid
        else:
            lo = mid + 1
    return g * B + lo


@cute.jit
def _tma_issue(
    tma_d: cute.CopyAtom,
    tma_s: cute.CopyAtom,
    phys: cutlass.Int32,
    g: cutlass.Int32,
    raw0: cutlass.Int32,
    bar0: cutlass.Int32,
    r: cutlass.Int32,
):
    """One thread: fetch KV head g of page ``phys`` into raw buffer r."""
    dst = raw0 + r * RAW_BYTES
    bar = bar0 + r * 8
    _fence_proxy_async()
    _mbar_expect_tx(bar, RAW_BYTES)
    _tma_load_4d(dst, _desc_addr(tma_d), g * 64, 0, 0, phys, bar)
    _tma_load_4d(dst + RAW_SCALE, _desc_addr(tma_s), 0, 0, 0, phys, bar)


@cute.jit
def _unpack_store(
    rD: cute.Tensor, rS: cute.Tensor, dead: cutlass.Boolean, dst: cute.Tensor
):
    """Unpack 64 E2M1 values with four E4M3 scales to BF16 and store them.

    Byte tables turn each 4-bit code into 64 + 2 v. Under a 0x43 high byte that is the BF16 number
    192 + 2 v, and one FMA gives (192 + 2 v) * (s / 2) - 96 s = v s, which BF16 holds exactly. The
    scale byte's E4M3 fields, shifted into BF16 position, read as s * 2^-120, and two FMAs scale them
    to s / 2 and -96 s. A NaN scale (0x7F, 0xFF) gives NaN values. ``dead`` keys lie at or beyond the
    request's length and unpack to 0. The softmax gives them weight 0 as well, but that alone would
    let a NaN or infinity in stale cache bytes through, since 0 * NaN is NaN.
    """
    kw = cute.make_rmem_tensor((4, 2), cutlass.Int32)
    cute.autovec_copy(rD, kw)
    sw = rS[0]
    if dead:
        sw = cutlass.Int32(0)
    dst_w = cute.recast_tensor(dst, cutlass.Int32)
    for g4 in cutlass.range_constexpr(4):
        sp = (_prmt(sw, sw, SC_SEL + 0x1111 * g4) << 4) & SC_MASK
        sa = _fma_bf16x2(sp, BF2_2P119, BF2_NEG0)
        sc = _fma_bf16x2(sp, BF2_M96P120, BF2_NEG0)
        for j2 in cutlass.range_constexpr(2):
            w = kw[2 * g4 + j2]
            wm = w & 0x77777777
            out = cute.make_rmem_tensor((4,), cutlass.Int32)
            for hh in cutlass.range_constexpr(2):
                sel = w if hh == 0 else (w >> 16)
                selm = wm if hh == 0 else (wm >> 16)
                lo = _prmt(TP_LO, TP_HI, sel) + _prmt(TN_LO, TN_HI, selm)
                out[2 * hh] = _fma_bf16x2(_prmt(lo, C43, 0x4140), sa, sc)
                out[2 * hh + 1] = _fma_bf16x2(_prmt(lo, C43, 0x4342), sa, sc)
            cute.autovec_copy(out, cute.local_tile(dst_w, (4,), (2 * g4 + j2,)))
    # A NaN scale (0x7F or 0xFF) makes its 16 values NaN.
    nan = ((sw & 0x7F7F7F7F) + 0x01010101) & ~0x7F7F7F7F
    if nan != 0:
        for g4 in cutlass.range_constexpr(4):
            if ((nan >> (8 * g4)) & 0x80) != 0:
                bad = cute.make_rmem_tensor((4,), cutlass.Int32)
                bad.fill(-1)
                for j2 in cutlass.range_constexpr(2):
                    cute.autovec_copy(bad, cute.local_tile(dst_w, (4,), (2 * g4 + j2,)))


@cute.jit
def _job_unpack(
    jx: cutlass.Int32,
    natural: cutlass.Constexpr,
    tidx: cutlass.Int32,
    u_row: cutlass.Int32,
    u_tok: cutlass.Int32,
    u_half: cutlass.Int32,
    g: cutlass.Int32,
    k4: cutlass.Int32,
    lane: cutlass.Int32,
    dead: cutlass.Boolean,
    sRawD: cute.Tensor,
    sRawS: cute.Tensor,
    r: cutlass.Int32,
    sKV2: cute.Tensor,
    st: cutlass.Int32,
):
    """Unpack 16 token rows of part jx (0: K, 1: V) from raw buffer r into stage st."""
    rD = sRawD[None, u_half, u_tok, jx, r]
    rS = sRawS[None, u_half, g, u_tok, jx, r]
    if cutlass.const_expr(natural):
        _unpack_store(
            rD, rS, dead, cute.local_tile(sKV2[u_row, None, st], (64,), (u_half,))
        )
    else:
        job = k4 + 4 * jx
        _unpack_store(
            rD,
            rS,
            dead,
            cute.local_tile(sKV2[16 * job + lane // 2, None, st], (64,), (lane % 2,)),
        )


@cute.jit
def _wait_raw(bar0: cutlass.Int32, rq: cutlass.Int32):
    """Wait for the CTA's fetch number rq."""
    _mbar_wait(bar0 + (rq & 1) * 8, (rq >> 1) & 1)


@cute.jit
def _bt_ahead(
    mBT: cute.Tensor,
    b: cutlass.Int32,
    pn: cutlass.Int32,
    sBT: cute.Tensor,
    atom_bt: cute.CopyAtom,
):
    """Copy page pn's block-table entry into a two-entry ring, one page before it is needed."""
    cute.copy(
        atom_bt,
        cute.local_tile(mBT[b, None], (1,), (pn,)),
        cute.local_tile(sBT, (1,), (pn & 1,)),
    )
    cute.arch.cp_async_commit_group()


def _site_mask(groups):
    """Union of the class masks of a site's groups."""
    m = 0
    for ent in groups:
        m |= ent[0]
    return m


def _jx_of(job, jxb, cls):
    """The job index: a constant, or this class's bit of ``jxb``."""
    if job is not None:
        return job
    return (cutlass.Int32(jxb) >> cls) & 1


@cute.jit
def _wait_empty(sync0: cutlass.Int32, rq: cutlass.Int32):
    """Before page rq overwrites its stage, wait until page rq - 2 has been read by every thread."""
    if rq >= 2:
        _mbar_poll(sync0 + 8 * (2 + (rq & 1)), ((rq - 2) >> 1) & 1)


def _last_masks(cfg, si):
    """Per group of site si, the classes for which it is the last unpack of the page."""
    last = {}
    for s in (1, 2, 3):
        for gi, ent in enumerate(cfg.sites[s]):
            for ci in range(2):
                if ent[0] >> ci & 1:
                    last[ci] = (s, gi)
    return tuple(
        sum(1 << ci for ci in range(2) if last.get(ci) == (si, gi))
        for gi in range(len(cfg.sites[si]))
    )


def _nojob_mask(cfg):
    """The classes that unpack nothing in the page loop."""
    m = 0
    for s in (1, 2, 3):
        m |= _site_mask(cfg.sites[s])
    return 3 & ~m


@cute.jit
def _group_unpack(
    cfg: cutlass.Constexpr,
    ent: cutlass.Constexpr,
    in_loop: cutlass.Constexpr,
    lm: cutlass.Constexpr,
    pn: cutlass.Int32,
    p1: cutlass.Int32,
    sl: cutlass.Int32,
    cls: cutlass.Int32,
    tidx: cutlass.Int32,
    u_row: cutlass.Int32,
    u_tok: cutlass.Int32,
    u_half: cutlass.Int32,
    g: cutlass.Int32,
    k4: cutlass.Int32,
    lane: cutlass.Int32,
    sRawD: cute.Tensor,
    sRawS: cute.Tensor,
    bar0: cutlass.Int32,
    rq: cutlass.Int32,
    sKV2: cute.Tensor,
    st: cutlass.Int32,
    sync0: cutlass.Int32,
):
    """Unpack page pn's jobs of one group into stage st.

    With stage mbarriers, the classes in ``lm`` finish their page here and arrive on FULL.
    """
    mask, jobs, jxb, nat = ent
    r = rq & 1
    if cutlass.const_expr(in_loop):
        if pn < p1:
            _wait_raw(bar0, rq)
            if cutlass.const_expr(cfg.stage_mbarriers):
                _wait_empty(sync0, rq)
            for ji in cutlass.range_constexpr(len(jobs)):
                _job_unpack(
                    _jx_of(jobs[ji], jxb, cls),
                    nat[ji],
                    tidx,
                    u_row,
                    u_tok,
                    u_half,
                    g,
                    k4,
                    lane,
                    pn * PAGE + u_tok >= sl,
                    sRawD,
                    sRawS,
                    r,
                    sKV2,
                    st,
                )
            if cutlass.const_expr(cfg.stage_mbarriers and lm == mask):
                _mbar_arrive(sync0 + 8 * r)
    else:
        if cutlass.const_expr(cfg.stage_mbarriers):
            _wait_empty(sync0, rq)
        for ji in cutlass.range_constexpr(len(jobs)):
            _job_unpack(
                _jx_of(jobs[ji], jxb, cls),
                nat[ji],
                tidx,
                u_row,
                u_tok,
                u_half,
                g,
                k4,
                lane,
                pn * PAGE + u_tok >= sl,
                sRawD,
                sRawS,
                r,
                sKV2,
                st,
            )


@cute.jit
def _site_unpack(
    cfg: cutlass.Constexpr,
    groups: cutlass.Constexpr,
    lms: cutlass.Constexpr,
    in_loop: cutlass.Constexpr,
    pn: cutlass.Int32,
    p1: cutlass.Int32,
    sl: cutlass.Int32,
    cls: cutlass.Int32,
    warp: cutlass.Int32,
    tidx: cutlass.Int32,
    u_row: cutlass.Int32,
    u_tok: cutlass.Int32,
    u_half: cutlass.Int32,
    g: cutlass.Int32,
    k4: cutlass.Int32,
    lane: cutlass.Int32,
    sRawD: cute.Tensor,
    sRawS: cute.Tensor,
    bar0: cutlass.Int32,
    rq: cutlass.Int32,
    sKV2: cute.Tensor,
    st: cutlass.Int32,
    sync0: cutlass.Int32,
):
    """Unpack the jobs that one site gives to the warp's class."""
    for gi in cutlass.range_constexpr(len(groups)):
        mask = groups[gi][0]
        lm = lms[gi] if len(lms) > 0 else 0
        if cutlass.const_expr(mask == 3):
            _group_unpack(
                cfg,
                groups[gi],
                in_loop,
                lm,
                pn,
                p1,
                sl,
                cls,
                tidx,
                u_row,
                u_tok,
                u_half,
                g,
                k4,
                lane,
                sRawD,
                sRawS,
                bar0,
                rq,
                sKV2,
                st,
                sync0,
            )
        elif cutlass.const_expr(mask == 1):
            if warp < NUM_WARPS // 2:
                _group_unpack(
                    cfg,
                    groups[gi],
                    in_loop,
                    lm,
                    pn,
                    p1,
                    sl,
                    cls,
                    tidx,
                    u_row,
                    u_tok,
                    u_half,
                    g,
                    k4,
                    lane,
                    sRawD,
                    sRawS,
                    bar0,
                    rq,
                    sKV2,
                    st,
                    sync0,
                )
        else:
            if warp >= NUM_WARPS // 2:
                _group_unpack(
                    cfg,
                    groups[gi],
                    in_loop,
                    lm,
                    pn,
                    p1,
                    sl,
                    cls,
                    tidx,
                    u_row,
                    u_tok,
                    u_half,
                    g,
                    k4,
                    lane,
                    sRawD,
                    sRawS,
                    bar0,
                    rq,
                    sKV2,
                    st,
                    sync0,
                )


@cute.jit
def _piece_mma(
    NK: cutlass.Constexpr,
    si: cutlass.Constexpr,
    kblk: cutlass.Int32,
    p: cutlass.Int32,
    lastk: cutlass.Int32,
    sKVs: cute.Tensor,
    tSrQ_s: cute.Tensor,
    acc_o_s: cute.Tensor,
    m_run: cute.Tensor,
    l_run: cute.Tensor,
    tiled_mma,
    thr_mma,
    thr_copy_K,
    thr_copy_V,
    copy_K,
    copy_V,
):
    """One page for one tile: 16 query heads against NK keys (a whole page, a half or a quarter)."""
    sKp = cute.local_tile(cute.local_tile(sKVs, (PAGE, D), (0, 0)), (NK, D), (kblk, 0))
    sVt = cute.make_tensor(
        cute.local_tile(sKVs, (PAGE, D), (1, 0)).iterator,
        cute.make_layout((D, PAGE), stride=(1, DPAD)),
    )
    sVp = cute.local_tile(sVt, (D, NK), (0, kblk))
    tSsK = thr_copy_K.partition_S(sKp)
    tOsV = thr_copy_V.partition_S(sVp)
    tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sKp))
    tSrK_view = thr_copy_K.retile(tSrK)
    tOrV = thr_mma.make_fragment_B(thr_mma.partition_B(sVp))
    tOrV_view = thr_copy_V.retile(tOrV)
    sPd = cute.make_tensor(sKVs.iterator, cute.make_layout((G, NK), stride=(DPAD, 1)))
    tOrP_proto = thr_mma.make_fragment_A(thr_mma.partition_A(sPd))
    acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((G, NK)), cutlass.Float32)
    # The m16n8 accumulators of two neighbouring key tiles are exactly one A fragment: P needs no
    # shuffle between the two multiplies.
    rP = cute.make_rmem_tensor_like(acc_S, cutlass.BFloat16)

    tOrP = cute.make_tensor(rP.iterator, cute.make_layout(tOrP_proto.shape))
    tScS = thr_mma.partition_C(cute.make_identity_tensor((G, NK)))
    # lastk is relative to the piece's first key: key c is hidden iff p * 64 + c > lastk.
    key0 = p * PAGE

    # S = Q K^T.
    acc_S.fill(0.0)
    for k in cutlass.range_constexpr(D // 16):
        cute.copy(copy_K, tSsK[None, None, k], tSrK_view[None, None, k])
        cute.gemm(tiled_mma, acc_S, tSrQ_s[None, None, k], tSrK[None, None, k], acc_S)

    mx0 = cutlass.Float32(NEG_INF)
    mx1 = cutlass.Float32(NEG_INF)
    # Mask hidden keys; skipped when the whole piece is visible (the same for the whole warp).
    if key0 + (NK - 1) <= lastk:
        mx0, mx1 = _rowmax(acc_S)
    else:
        for i in cutlass.range_constexpr(cute.size(acc_S)):
            key = key0 + tScS[i][1]
            sv = acc_S[i]
            if key > lastk:
                sv = cutlass.Float32(NEG_INF)
            acc_S[i] = sv
        mx0, mx1 = _rowmax(acc_S)
    # Row max over the four threads that share the row.
    qa0 = cute.arch.shuffle_sync_bfly(mx0, 1)
    qb0 = cute.arch.shuffle_sync_bfly(mx0, 2)
    qc0 = cute.arch.shuffle_sync_bfly(mx0, 3)
    qa1 = cute.arch.shuffle_sync_bfly(mx1, 1)
    qb1 = cute.arch.shuffle_sync_bfly(mx1, 2)
    qc1 = cute.arch.shuffle_sync_bfly(mx1, 3)
    mx0 = cute.arch.fmax(cute.arch.fmax(mx0, qa0), cute.arch.fmax(qb0, qc0))
    mx1 = cute.arch.fmax(cute.arch.fmax(mx1, qa1), cute.arch.fmax(qb1, qc1))

    # Online softmax in FP32. The output is rescaled only if some row max of the warp changed.
    mn0 = cute.arch.fmax(m_run[2 * si], mx0)
    mn1 = cute.arch.fmax(m_run[2 * si + 1], mx1)
    same = _warp_same2(mn0, m_run[2 * si], mn1, m_run[2 * si + 1])
    alpha0 = cute.math.exp2((m_run[2 * si] - mn0) * SCALE_LOG2, fastmath=True)
    alpha1 = cute.math.exp2((m_run[2 * si + 1] - mn1) * SCALE_LOG2, fastmath=True)
    m_run[2 * si] = mn0
    m_run[2 * si + 1] = mn1
    ms0 = mn0 * SCALE_LOG2
    ms1 = mn1 * SCALE_LOG2
    sm0 = cutlass.Float32(0.0)
    sm1 = cutlass.Float32(0.0)
    for i in cutlass.range_constexpr(cute.size(acc_S)):
        if ((i >> 1) & 1) == 0:
            pv = cute.math.exp2(acc_S[i] * SCALE_LOG2 - ms0, fastmath=True)
            sm0 = sm0 + pv
            acc_S[i] = pv
        else:
            pv = cute.math.exp2(acc_S[i] * SCALE_LOG2 - ms1, fastmath=True)
            sm1 = sm1 + pv
            acc_S[i] = pv
    l_run[2 * si] = l_run[2 * si] * alpha0 + sm0
    l_run[2 * si + 1] = l_run[2 * si + 1] * alpha1 + sm1
    rP.store(acc_S.load().to(cutlass.BFloat16))
    if same == 0:
        for i in cutlass.range_constexpr(cute.size(acc_o_s)):
            if ((i >> 1) & 1) == 0:
                acc_o_s[i] = acc_o_s[i] * alpha0
            else:
                acc_o_s[i] = acc_o_s[i] * alpha1

    # O += P V.
    for kk in cutlass.range_constexpr(NK // 16):
        cute.copy(copy_V, tOsV[None, None, kk], tOrV_view[None, None, kk])
        cute.gemm(
            tiled_mma, acc_o_s, tOrP[None, None, kk], tOrV[None, None, kk], acc_o_s
        )


@cute.kernel
def _attn_split_kernel(
    mQ: cute.Tensor,
    tma_d: cute.CopyAtom,
    tma_s: cute.CopyAtom,
    mBT: cute.Tensor,
    mSL: cute.Tensor,
    mO: cute.Tensor,
    mWO: cute.Tensor,
    mWML: cute.Tensor,
    B: cutlass.Int32,
    T: cutlass.Int32,
    NC: cutlass.Int32,
    cfg: cutlass.Constexpr,
):
    """One CTA per SM: compute this CTA's share of the (unit, page) steps."""
    # The merge kernel may start now. It waits for the end of this kernel before it reads the workspace.
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    c, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32

    smem = SmemAllocator()

    # Two BF16 stages: rows 0..63 = K (key, dim), rows 64..127 = V.
    sKV2 = smem.allocate_tensor(
        cutlass.BFloat16,
        cute.make_layout((2 * PAGE, D, STAGES), stride=(DPAD, 1, 2 * PAGE * DPAD)),
        16,
    )

    # Two raw buffers, the TMA destinations.
    sRaw = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout(RAW_BUFS * RAW_WORDS), 128
    )

    sRawD = cute.make_tensor(
        sRaw.iterator,
        cute.make_layout(
            ((4, 2), 2, PAGE, 2, RAW_BUFS), stride=((1, 4), 8, 16, 16 * PAGE, RAW_WORDS)
        ),
    )
    sRawS = cute.make_tensor(
        sRaw.iterator + RAW_SCALE // 4,
        cute.make_layout(
            (1, 2, HKV, PAGE, 2, RAW_BUFS), stride=(1, 1, 2, 4, 4 * PAGE, RAW_WORDS)
        ),
    )

    # One mbarrier per raw buffer, then FULL[0..1] and EMPTY[0..1] of the stages if used.
    sBar = smem.allocate_tensor(
        cutlass.Int64, cute.make_layout(RAW_BUFS + (4 if cfg.stage_mbarriers else 0)), 8
    )
    sBT = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2), 16)
    raw0 = sRaw.iterator.toint()
    bar0 = sBar.iterator.toint()
    sync0 = bar0
    if cutlass.const_expr(cfg.stage_mbarriers):
        sync0 = bar0 + 8 * RAW_BUFS
    sIncl = smem.allocate_tensor(cutlass.Int32, cute.make_layout(MAX_B), 16)
    sWarp = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NUM_WARPS), 16)

    # Between units the stages are free: scratch space for merging the pieces of a cut token.
    sScr = cute.make_tensor(
        cute.recast_ptr(sKV2.iterator, dtype=cutlass.Float32),
        cute.make_layout((NUM_WARPS, SCR_W, 32), stride=(SCR_W * 32, 32, 1)),
    )
    sKV0 = sKV2[None, None, 0]
    sQd = cute.make_tensor(sKV0.iterator, cute.make_layout((G, D), stride=(DPAD, 1)))
    atom_bt = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(
            cache_mode=cute.nvgpu.cpasync.LoadCacheMode.ALWAYS
        ),
        cutlass.Int32,
        num_bits_per_copy=32,
    )
    if tidx == 0:
        for r0 in cutlass.range_constexpr(RAW_BUFS):
            _mbar_init(bar0 + 8 * r0, 1)
        if cutlass.const_expr(cfg.stage_mbarriers):
            for r0 in cutlass.range_constexpr(4):
                _mbar_init(sync0 + 8 * r0, NUM_THREADS)
        _mbar_fence_init()

    tiled_mma = cute.make_tiled_mma(
        cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
        (1, 1, 1),
    )
    thr_mma = tiled_mma.get_slice(lane)
    copy_K = cute.make_tiled_copy_B(
        cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), cutlass.BFloat16
        ),
        tiled_mma,
    )
    copy_V = cute.make_tiled_copy_B(
        cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 2), cutlass.BFloat16
        ),
        tiled_mma,
    )
    thr_copy_K = copy_K.get_slice(lane)
    thr_copy_V = copy_V.get_slice(lane)

    # Placement. Slot x = slot * 8 + warp. Whole tiles fill x = 0 .. NW - 1; the T % 4 leftover tokens
    # are cut into halves or quarters of a page on slot 1, one piece per sub-partition. T = 7 and 15
    # keep whole tiles: 7 was slower when cut, and 15 does not divide evenly.
    Fq = T // 4
    Rq = T - 4 * Fq
    NW = 4 * Fq
    if T == 15:
        NW = cutlass.Int32(15)
    if T == 7:
        NW = cutlass.Int32(7)
    j0 = cutlass.Int32(-1)
    if warp < NW:
        j0 = warp
    j1 = cutlass.Int32(-1)
    nk1 = cutlass.Int32(PAGE)
    kb1 = cutlass.Int32(0)
    if 8 + warp < NW:
        j1 = 8 + warp
    else:
        if NW < T:
            if warp >= 4:
                r4 = warp - 4
                if Rq == 1:
                    j1 = 4 * Fq
                    nk1 = cutlass.Int32(16)
                    kb1 = r4
                if Rq >= 2:
                    j1 = 4 * Fq + r4 // 2
                    nk1 = cutlass.Int32(32)
                    kb1 = r4 % 2
            else:
                if Rq == 3:
                    j1 = 4 * Fq + 2
                    nk1 = cutlass.Int32(16)
                    kb1 = warp
    has_pieces = cutlass.Int32(0)
    if NW < T:
        has_pieces = cutlass.Int32(1)

    _page_prefix(mSL, B, sIncl, sWarp, tidx)

    tSrQ = []
    acc_O = []
    for _ in cutlass.range_constexpr(SLOTS):
        tSrQ.append(thr_mma.make_fragment_A(thr_mma.partition_A(sQd)))
        acc_O.append(
            cute.make_rmem_tensor(thr_mma.partition_shape_C((G, D)), cutlass.Float32)
        )

    m_run = cute.make_rmem_tensor((2 * SLOTS,), cutlass.Float32)
    l_run = cute.make_rmem_tensor((2 * SLOTS,), cutlass.Float32)

    # Unpack: lane l of a warp converts token 16 * k4 + l // 2, half row l % 2.
    k4 = warp % 4
    u_tok = 16 * k4 + lane // 2
    u_half = lane % 2
    ucls = warp // 4
    u_row = tidx // 2
    issuer = tidx == 32 * cfg.issuer_warp

    cute.arch.barrier()

    # This CTA's share [st, en) of the W steps.
    S = sIncl[B - 1]
    W = 2 * S
    st = _share_start(c, W, NC)
    en = _share_start(c + 1, W, NC)
    if st < en:
        u_first = _unit_of(st, S, B, sIncl)
        u_last = _unit_of(en - 1, S, B, sIncl)
        for u in cutlass.range(u_first, u_last + 1, unroll=1):
            g = cutlass.Int32(0)
            b = u
            if u >= B:
                g = cutlass.Int32(1)
                b = u - B
            pre = cutlass.Int32(0)
            if b > 0:
                pre = sIncl[b - 1]
            # The unit's steps [U0, U1) and this CTA's pages [p0, p1) of it.
            U0 = g * S + pre
            U1 = g * S + sIncl[b]
            # A request of length 0 has no pages: it is skipped, and its output is not written.
            if U0 < U1:
                p0 = cutlass.Int32(0)
                if st > U0:
                    p0 = st - U0
                p1 = U1 - U0
                if en < U1:
                    p1 = en - U0
                # whole: finish here. Otherwise write workspace slot 0 (started before the share) or 1.
                whole = cutlass.Int32(1)
                slot = cutlass.Int32(1)
                if st > U0:
                    whole = cutlass.Int32(0)
                    slot = cutlass.Int32(0)
                if en < U1:
                    whole = cutlass.Int32(0)
                sl = mSL[b]

                # Last key each slot's token sees, relative to its piece; -1 for an empty slot.
                lastq = []
                for s0 in cutlass.range_constexpr(SLOTS):
                    js = j0 if s0 == 0 else j1
                    lk = sl - T + js
                    if cutlass.const_expr(s0 == 1):
                        lk = lk - nk1 * kb1
                    if js >= 0:
                        gQ = cute.local_tile(mQ[b * T + js, None, None], (G, D), (g, 0))
                        cute.autovec_copy(thr_mma.partition_A(gQ), tSrQ[s0])
                    else:
                        lk = cutlass.Int32(-1)
                    acc_O[s0].fill(0.0)
                    lastq.append(lk)
                m_run.fill(MAX_START)
                l_run.fill(0.0)

                # Prologue: fetch pages p0 and p0 + 1, unpack p0. Page p is the CTA's fetch nb + p, which
                # gives its raw buffer and mbarrier phase, with no state carried between units.
                nb = U0 - st
                if issuer:
                    _tma_issue(tma_d, tma_s, mBT[b, p0], g, raw0, bar0, (nb + p0) & 1)
                    if p0 + 1 < p1:
                        _tma_issue(
                            tma_d,
                            tma_s,
                            mBT[b, p0 + 1],
                            g,
                            raw0,
                            bar0,
                            (nb + p0 + 1) & 1,
                        )
                    if p0 + 2 < p1:
                        _bt_ahead(mBT, b, p0 + 2, sBT, atom_bt)
                _wait_raw(bar0, nb + p0)
                st0 = cutlass.Int32(0)
                if cutlass.const_expr(cfg.stage_mbarriers):
                    st0 = (nb + p0) & 1
                _site_unpack(
                    cfg,
                    cfg.sites[0],
                    (),
                    False,
                    p0,
                    p1,
                    sl,
                    ucls,
                    warp,
                    tidx,
                    u_row,
                    u_tok,
                    u_half,
                    g,
                    k4,
                    lane,
                    sRawD,
                    sRawS,
                    bar0,
                    nb + p0,
                    sKV2,
                    st0,
                    sync0,
                )
                if cutlass.const_expr(cfg.stage_mbarriers):
                    _mbar_arrive(sync0 + 8 * st0)
                cute.arch.barrier()

                for p in cutlass.range(p0, p1, unroll=1):
                    s = (p - p0) & 1
                    rq = nb + p

                    if cutlass.const_expr(cfg.stage_mbarriers):
                        s = rq & 1
                    if cutlass.const_expr(cfg.stage_mbarriers):
                        _mbar_poll(sync0 + 8 * s, (rq >> 1) & 1)
                        if cutlass.const_expr(_nojob_mask(cfg) != 0):
                            if ((cutlass.Int32(_nojob_mask(cfg)) >> ucls) & 1) != 0:
                                if p + 1 < p1:
                                    _mbar_arrive(sync0 + 8 * (s ^ 1))

                    if issuer:
                        # Refill the raw buffer that page p has left free with page p + 2.
                        if p + 2 < p1:
                            cute.arch.cp_async_wait_group(0)
                            _tma_issue(
                                tma_d, tma_s, sBT[(p + 2) & 1], g, raw0, bar0, rq & 1
                            )
                            if p + 3 < p1:
                                _bt_ahead(mBT, b, p + 3, sBT, atom_bt)

                    if cutlass.const_expr(len(cfg.sites[1]) > 0):
                        _site_unpack(
                            cfg,
                            cfg.sites[1],
                            _last_masks(cfg, 1),
                            True,
                            p + 1,
                            p1,
                            sl,
                            ucls,
                            warp,
                            tidx,
                            u_row,
                            u_tok,
                            u_half,
                            g,
                            k4,
                            lane,
                            sRawD,
                            sRawS,
                            bar0,
                            rq + 1,
                            sKV2,
                            s ^ 1,
                            sync0,
                        )

                    sKVs = sKV2[None, None, s]

                    if p * PAGE <= lastq[0]:
                        if cutlass.const_expr(cfg.stage_mbarriers):
                            if warp >= NUM_WARPS // 2:
                                _wait_empty(sync0, rq + 1)
                        _piece_mma(
                            PAGE,
                            0,
                            cutlass.Int32(0),
                            p,
                            lastq[0],
                            sKVs,
                            tSrQ[0],
                            acc_O[0],
                            m_run,
                            l_run,
                            tiled_mma,
                            thr_mma,
                            thr_copy_K,
                            thr_copy_V,
                            copy_K,
                            copy_V,
                        )

                    if cutlass.const_expr(len(cfg.sites[2]) > 0):
                        _site_unpack(
                            cfg,
                            cfg.sites[2],
                            _last_masks(cfg, 2),
                            True,
                            p + 1,
                            p1,
                            sl,
                            ucls,
                            warp,
                            tidx,
                            u_row,
                            u_tok,
                            u_half,
                            g,
                            k4,
                            lane,
                            sRawD,
                            sRawS,
                            bar0,
                            rq + 1,
                            sKV2,
                            s ^ 1,
                            sync0,
                        )

                    if p * PAGE <= lastq[1]:
                        if nk1 == PAGE:
                            _piece_mma(
                                PAGE,
                                1,
                                cutlass.Int32(0),
                                p,
                                lastq[1],
                                sKVs,
                                tSrQ[1],
                                acc_O[1],
                                m_run,
                                l_run,
                                tiled_mma,
                                thr_mma,
                                thr_copy_K,
                                thr_copy_V,
                                copy_K,
                                copy_V,
                            )
                        elif nk1 == 32:
                            _piece_mma(
                                32,
                                1,
                                kb1,
                                p,
                                lastq[1],
                                sKVs,
                                tSrQ[1],
                                acc_O[1],
                                m_run,
                                l_run,
                                tiled_mma,
                                thr_mma,
                                thr_copy_K,
                                thr_copy_V,
                                copy_K,
                                copy_V,
                            )
                        else:
                            _piece_mma(
                                16,
                                1,
                                kb1,
                                p,
                                lastq[1],
                                sKVs,
                                tSrQ[1],
                                acc_O[1],
                                m_run,
                                l_run,
                                tiled_mma,
                                thr_mma,
                                thr_copy_K,
                                thr_copy_V,
                                copy_K,
                                copy_V,
                            )

                    if cutlass.const_expr(len(cfg.sites[3]) > 0):
                        _site_unpack(
                            cfg,
                            cfg.sites[3],
                            _last_masks(cfg, 3),
                            True,
                            p + 1,
                            p1,
                            sl,
                            ucls,
                            warp,
                            tidx,
                            u_row,
                            u_tok,
                            u_half,
                            g,
                            k4,
                            lane,
                            sRawD,
                            sRawS,
                            bar0,
                            rq + 1,
                            sKV2,
                            s ^ 1,
                            sync0,
                        )
                    if cutlass.const_expr(cfg.stage_mbarriers):
                        _mbar_arrive(sync0 + 8 * (2 + s))
                    else:
                        cute.arch.barrier()
                if cutlass.const_expr(cfg.stage_mbarriers):
                    cute.arch.barrier()

                # Merge the pieces of a cut token: each stores its state, the first one folds them in.
                if has_pieces == 1:
                    if nk1 < PAGE:
                        if kb1 > 0:
                            for v in cutlass.range_constexpr(NOV):
                                sScr[warp, v, lane] = acc_O[1][v]
                            sScr[warp, 64, lane] = m_run[2]
                            sScr[warp, 65, lane] = m_run[3]
                            sScr[warp, 66, lane] = l_run[2]
                            sScr[warp, 67, lane] = l_run[3]
                    cute.arch.barrier()
                    if nk1 < PAGE:
                        if kb1 == 0:
                            npart = PAGE // nk1 - 1
                            M0 = m_run[2]
                            M1 = m_run[3]
                            for k1 in cutlass.range(1, npart + 1, unroll=1):
                                M0 = cute.arch.fmax(M0, sScr[warp + k1, 64, lane])
                                M1 = cute.arch.fmax(M1, sScr[warp + k1, 65, lane])
                            f0 = cutlass.Float32(0.0)
                            f1 = cutlass.Float32(0.0)
                            if m_run[2] > cutlass.Float32(NEG_INF):
                                f0 = cute.math.exp2((m_run[2] - M0) * SCALE_LOG2)
                            if m_run[3] > cutlass.Float32(NEG_INF):
                                f1 = cute.math.exp2((m_run[3] - M1) * SCALE_LOG2)
                            l_run[2] = l_run[2] * f0
                            l_run[3] = l_run[3] * f1
                            acc_m = acc_O[1]
                            for v in cutlass.range_constexpr(NOV):
                                if ((v >> 1) & 1) == 0:
                                    acc_m[v] = acc_m[v] * f0
                                else:
                                    acc_m[v] = acc_m[v] * f1
                            for k1 in cutlass.range(1, npart + 1, unroll=1):
                                wp = warp + k1
                                mp0 = sScr[wp, 64, lane]
                                mp1 = sScr[wp, 65, lane]
                                g0 = cutlass.Float32(0.0)
                                g1 = cutlass.Float32(0.0)
                                if mp0 > cutlass.Float32(NEG_INF):
                                    g0 = cute.math.exp2((mp0 - M0) * SCALE_LOG2)
                                if mp1 > cutlass.Float32(NEG_INF):
                                    g1 = cute.math.exp2((mp1 - M1) * SCALE_LOG2)
                                l_run[2] = l_run[2] + g0 * sScr[wp, 66, lane]
                                l_run[3] = l_run[3] + g1 * sScr[wp, 67, lane]
                                for v in cutlass.range_constexpr(NOV):
                                    if ((v >> 1) & 1) == 0:
                                        acc_m[v] = acc_m[v] + g0 * sScr[wp, v, lane]
                                    else:
                                        acc_m[v] = acc_m[v] + g1 * sScr[wp, v, lane]
                            m_run[2] = M0
                            m_run[3] = M1
                    cute.arch.barrier()

                # Finish the unit, or leave its partial state for the merge kernel.
                for sf in cutlass.range_constexpr(SLOTS):
                    jf = j0
                    if cutlass.const_expr(sf == 1):
                        jf = j1
                    fin = cutlass.Int32(0)
                    if jf >= 0:
                        fin = cutlass.Int32(1)
                    if cutlass.const_expr(sf == 1):
                        if kb1 > 0:
                            fin = cutlass.Int32(0)
                    if fin == 1:
                        lf0 = l_run[2 * sf]
                        lf1 = l_run[2 * sf + 1]
                        for off2 in cutlass.range_constexpr(1, 3):
                            lf0 = lf0 + cute.arch.shuffle_sync_bfly(lf0, off2)
                            lf1 = lf1 + cute.arch.shuffle_sync_bfly(lf1, off2)
                        acc_fin = acc_O[sf]
                        if whole == 1:
                            inv0 = cutlass.Float32(1.0) / lf0
                            inv1 = cutlass.Float32(1.0) / lf1
                            for i2 in cutlass.range_constexpr(cute.size(acc_fin)):
                                if ((i2 >> 1) & 1) == 0:
                                    acc_fin[i2] = acc_fin[i2] * inv0
                                else:
                                    acc_fin[i2] = acc_fin[i2] * inv1
                            rO = cute.make_rmem_tensor_like(acc_fin, cutlass.BFloat16)
                            rO.store(acc_fin.load().to(cutlass.BFloat16))
                            gO = cute.local_tile(
                                mO[b * T + jf, None, None], (G, D), (g, 0)
                            )
                            cute.autovec_copy(rO, thr_mma.partition_C(gO))
                        else:
                            widx = (c * 2 + slot) * T + jf
                            cute.autovec_copy(
                                acc_fin, thr_mma.partition_C(mWO[widx, None, None])
                            )
                            if lane % 4 == 0:
                                r0 = lane // 4
                                mWML[widx, r0, 0] = m_run[2 * sf]
                                mWML[widx, r0, 1] = lf0
                                mWML[widx, r0 + 8, 0] = m_run[2 * sf + 1]
                                mWML[widx, r0 + 8, 1] = lf1


@cute.jit
def _merge_parts(
    at: cute.Tensor,
    pos: cute.Tensor,
    c0: cutlass.Int32,
    c_first: cutlass.Int32,
    c_end: cutlass.Int32,
    q: cutlass.Int32,
    r: cutlass.Int32,
    NC: cutlass.Int32,
    T: cutlass.Int32,
    j: cutlass.Int32,
):
    """Workspace rows of the parts of CTAs c0, c0 + 1, ..., or -1 past c_end or for an empty share.

    With ``W = q * NC + r``, the share of CTA c has ``q`` steps, plus one when ``c * r mod NC``
    (``pos[0]``) carries, so the walk needs no division.
    """
    for i in cutlass.range_constexpr(MERGE_PARTS):
        c = c0 + i
        at[i] = cutlass.Int32(-1)
        size = q
        pos[0] = pos[0] + r
        if pos[0] >= NC:
            pos[0] = pos[0] - NC
            size = q + 1
        if (c <= c_end) & (size > 0):
            # The unit starts in the share of c_first (slot 1) and opens every later one (slot 0).
            slot = cutlass.Int32(0)
            if c == c_first:
                slot = cutlass.Int32(1)
            at[i] = (c * 2 + slot) * T + j


@cute.jit
def _load_parts(
    mWO: cute.Tensor,
    mWML: cute.Tensor,
    at: cute.Tensor,
    ms: cute.Tensor,
    ls: cute.Tensor,
    ro: cute.Tensor,
    row: cutlass.Int32,
    cblk: cutlass.Int32,
    sums: cutlass.Constexpr,
):
    """Load the row max of each part in ``at`` and, with ``sums``, its row sum and output values."""
    for i in cutlass.range_constexpr(MERGE_PARTS):
        ms[i] = cutlass.Float32(NEG_INF)
        if at[i] >= 0:
            ms[i] = mWML[at[i], row, 0]
            if cutlass.const_expr(sums):
                ls[i] = mWML[at[i], row, 1]
                cute.autovec_copy(
                    cute.local_tile(mWO[at[i], row, None], (MERGE_VEC,), (cblk,)),
                    ro[i, None],
                )


@cute.jit
def _add_parts(
    at: cute.Tensor,
    ms: cute.Tensor,
    ls: cute.Tensor,
    ro: cute.Tensor,
    rM: cute.Tensor,
    rL: cute.Tensor,
    acc: cute.Tensor,
):
    """Add the loaded parts, scaled to the row max ``rM``. A part that saw no visible key weighs 0."""
    for i in cutlass.range_constexpr(MERGE_PARTS):
        if at[i] >= 0:
            f = cutlass.Float32(0.0)
            if ms[i] > cutlass.Float32(NEG_INF):
                f = cute.math.exp2((ms[i] - rM[0]) * SCALE_LOG2)
            rL[0] = rL[0] + f * ls[i]
            for v in cutlass.range_constexpr(MERGE_VEC):
                acc[v] = acc[v] + f * ro[i, v]


@cute.jit
def _team_max(
    sM: cute.Tensor,
    rM: cute.Tensor,
    team: cutlass.Int32,
    cblk: cutlass.Int32,
    rows: cutlass.Int32,
    lrow: cutlass.Int32,
    R: cutlass.Int32,
):
    """Extend ``rM`` from the parts of one team to those of the R teams of the row."""
    if cblk == 0:
        sM[team] = rM[0]
    cute.arch.barrier()
    for k in cutlass.range(R, unroll=1):
        rM[0] = cute.arch.fmax(rM[0], sM[k * rows + lrow])


@cute.kernel
def _merge_kernel(
    mWO: cute.Tensor,
    mWML: cute.Tensor,
    mSL: cute.Tensor,
    mO: cute.Tensor,
    B: cutlass.Int32,
    T: cutlass.Int32,
    NC: cutlass.Int32,
    R: cutlass.Int32,
):
    """Grid (B * T, KV heads, R): combine the partial states of a unit cut by share boundaries.

    Each of the R CTAs takes ``16 / R`` rows. R is a power of two up to 16. A row takes a team of
    ``D / MERGE_VEC`` threads, so R teams work on each row: every team combines a consecutive run
    of the parts, and team ``run == 0`` adds the R results in order.

    The kernel launches while the split kernel runs. Up to the wait it reads only ``mSL``, which the
    split kernel does not write.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bj, g, z = cute.arch.block_idx()
    b = bj // T
    j = bj - b * T

    smem = SmemAllocator()
    sIncl = smem.allocate_tensor(cutlass.Int32, cute.make_layout(MAX_B), 16)
    sWarp = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NUM_WARPS), 16)
    # Per team: row max, row sum and output of its run of parts.
    sM = smem.allocate_tensor(cutlass.Float32, cute.make_layout(G), 16)
    sL = smem.allocate_tensor(cutlass.Float32, cute.make_layout(G), 16)
    sA = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout((G, D), stride=(D, 1)), 16
    )
    _page_prefix(mSL, B, sIncl, sWarp, tidx)
    cute.arch.barrier()

    S = sIncl[B - 1]
    W = 2 * S
    pre = cutlass.Int32(0)
    if b > 0:
        pre = sIncl[b - 1]
    U0 = g * S + pre
    U1 = g * S + sIncl[b]

    # The CTA holding step U0: the largest c with floor(c * W / NC) <= U0.
    c_first = cutlass.Int32(
        (cutlass.Int64(U0 + 1) * cutlass.Int64(NC) - 1) // cutlass.Int64(W)
    )
    rows = G // R
    # The partial states are complete and visible after this.
    cute.arch.griddepcontrol_wait()
    cut = _share_start(c_first + 1, W, NC) < U1
    if cut:
        c_last = cutlass.Int32(
            (cutlass.Int64(U1) * cutlass.Int64(NC) - 1) // cutlass.Int64(W)
        )
        team = tidx // (D // MERGE_VEC)
        cblk = tidx % (D // MERGE_VEC)
        lrow = team % rows
        run = team // rows
        row = z * rows + lrow
        # The parts of this team: CTAs c_lo to c_hi. With fewer parts than teams, some runs are empty.
        parts = c_last - c_first + 1
        c_lo = c_first + run * parts // R
        c_hi = c_first + (run + 1) * parts // R - 1
        rM = cute.make_rmem_tensor((1,), cutlass.Float32)
        rL = cute.make_rmem_tensor((1,), cutlass.Float32)
        acc = cute.make_rmem_tensor((MERGE_VEC,), cutlass.Float32)
        rM.fill(NEG_INF)
        rL.fill(0.0)
        acc.fill(0.0)
        # The row max of all parts comes first, then the sums weighted by it. Each step issues the
        # loads of MERGE_PARTS parts before it uses the first one, so the memory latency is paid once
        # a step. A team adds its parts in order of c.
        q = W // NC
        r = W - q * NC
        pos = cute.make_rmem_tensor((1,), cutlass.Int32)
        pos[0] = (c_lo * r) % NC
        # One register set per step that is kept.
        at, ms, ls, ro = [], [], [], []
        for _ in cutlass.range_constexpr(MERGE_ONCE):
            at.append(cute.make_rmem_tensor((MERGE_PARTS,), cutlass.Int32))
            ms.append(cute.make_rmem_tensor((MERGE_PARTS,), cutlass.Float32))
            ls.append(cute.make_rmem_tensor((MERGE_PARTS,), cutlass.Float32))
            ro.append(cute.make_rmem_tensor((MERGE_PARTS, MERGE_VEC), cutlass.Float32))
        # The longest run decides, so all teams of a row take the same branch and meet at its barrier.
        if (parts + R - 1) // R <= MERGE_ONCE * MERGE_PARTS:
            # Few parts: read each once and keep it until the row max is known.
            for h in cutlass.range_constexpr(MERGE_ONCE):
                c0 = c_lo + h * MERGE_PARTS
                _merge_parts(at[h], pos, c0, c_first, c_hi, q, r, NC, T, j)
                _load_parts(mWO, mWML, at[h], ms[h], ls[h], ro[h], row, cblk, True)
            for h in cutlass.range_constexpr(MERGE_ONCE):
                for i in cutlass.range_constexpr(MERGE_PARTS):
                    rM[0] = cute.arch.fmax(rM[0], ms[h][i])
            _team_max(sM, rM, team, cblk, rows, lrow, R)
            for h in cutlass.range_constexpr(MERGE_ONCE):
                _add_parts(at[h], ms[h], ls[h], ro[h], rM, rL, acc)
        else:
            # Many parts: one pass over the row maxima, one over everything.
            for c0 in cutlass.range(c_lo, c_hi + 1, MERGE_PARTS, unroll=1):
                _merge_parts(at[0], pos, c0, c_first, c_hi, q, r, NC, T, j)
                _load_parts(mWO, mWML, at[0], ms[0], ls[0], ro[0], row, cblk, False)
                for i in cutlass.range_constexpr(MERGE_PARTS):
                    rM[0] = cute.arch.fmax(rM[0], ms[0][i])
            _team_max(sM, rM, team, cblk, rows, lrow, R)
            pos[0] = (c_lo * r) % NC
            for c0 in cutlass.range(c_lo, c_hi + 1, MERGE_PARTS, unroll=1):
                _merge_parts(at[0], pos, c0, c_first, c_hi, q, r, NC, T, j)
                _load_parts(mWO, mWML, at[0], ms[0], ls[0], ro[0], row, cblk, True)
                _add_parts(at[0], ms[0], ls[0], ro[0], rM, rL, acc)
        if cblk == 0:
            sL[team] = rL[0]
        for v in cutlass.range_constexpr(MERGE_VEC):
            sA[team, cblk * MERGE_VEC + v] = acc[v]
        cute.arch.barrier()
        if run == 0:
            for k in cutlass.range(1, R, unroll=1):
                rL[0] = rL[0] + sL[k * rows + lrow]
                for v in cutlass.range_constexpr(MERGE_VEC):
                    acc[v] = acc[v] + sA[k * rows + lrow, cblk * MERGE_VEC + v]
            inv = cutlass.Float32(1.0) / rL[0]
            for i in cutlass.range_constexpr(MERGE_VEC):
                acc[i] = acc[i] * inv
            rb = cute.make_rmem_tensor((MERGE_VEC,), cutlass.BFloat16)
            rb.store(acc.load().to(cutlass.BFloat16))
            cute.autovec_copy(
                rb,
                cute.local_tile(
                    mO[b * T + j, g * G + row, None], (MERGE_VEC,), (cblk,)
                ),
            )


@cute.jit
def _split_launch(
    mQ: cute.Tensor,
    mKV: cute.Tensor,
    mBT: cute.Tensor,
    mSL: cute.Tensor,
    mO: cute.Tensor,
    mWO: cute.Tensor,
    mWML: cute.Tensor,
    B: cutlass.Int32,
    T: cutlass.Int32,
    NC: cutlass.Int32,
    stream,
    cfg: cutlass.Constexpr,
):
    # Dims of both descriptors: byte in the row, token, K / V part, page. A box covers the 64 tokens
    # of both parts of one page: 64 B data rows of one head, or 16 B scale rows of both heads.
    NP = mKV.shape[0]
    gD = cute.make_tensor(
        mKV.iterator + OFF_K_DATA,
        cute.make_layout(
            (2 * 64, PAGE, 2, NP),
            stride=(1, 2 * 64, OFF_V_DATA - OFF_K_DATA, PAGE_BYTES),
        ),
    )
    gS = cute.make_tensor(
        mKV.iterator + OFF_K_SCALE,
        cute.make_layout(
            (2 * 8, PAGE, 2, NP),
            stride=(1, 2 * 8, OFF_V_SCALE - OFF_K_SCALE, PAGE_BYTES),
        ),
    )
    tma_d, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        gD,
        cute.make_layout((64, PAGE, 2), stride=(1, 64, 64 * PAGE)),
        (64, PAGE, 2),
    )
    tma_s, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        gS,
        cute.make_layout((16, PAGE, 2), stride=(1, 16, 16 * PAGE)),
        (16, PAGE, 2),
    )
    _attn_split_kernel(mQ, tma_d, tma_s, mBT, mSL, mO, mWO, mWML, B, T, NC, cfg).launch(
        grid=(NC, 1, 1), block=(NUM_THREADS, 1, 1), stream=stream
    )


@cute.jit
def _merge_launch(
    mWO: cute.Tensor,
    mWML: cute.Tensor,
    mSL: cute.Tensor,
    mO: cute.Tensor,
    B: cutlass.Int32,
    T: cutlass.Int32,
    NC: cutlass.Int32,
    R: cutlass.Int32,
    stream,
):
    _merge_kernel(mWO, mWML, mSL, mO, B, T, NC, R).launch(
        grid=(B * T, HKV, R),
        block=(NUM_THREADS, 1, 1),
        stream=stream,
        use_pdl=True,
    )


def _fake(dtype, shape, align, **kwargs):
    order = tuple(reversed(range(len(shape))))
    return make_fake_compact_tensor(
        dtype, shape, stride_order=order, assumed_align=align, **kwargs
    )


@functools.cache
def get_kernels(q_len: int, device: torch.device):
    """The (split, merge) kernels for ``q_len`` query tokens per request, compiled or from disk.

    Everything but the split configuration is a runtime argument, so batch size, lengths, page
    count and page-table width never cause a compilation.
    """
    cfg = SPLIT_CONFIGS[q_len]
    with torch.cuda.device(device):
        return _build_split(cfg, device), _build_merge(device)


@functools.cache
def _build_split(cfg: SplitConfig, device: torch.device):
    from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel

    one = cutlass.Int32(1)
    plan = "_".join("".join(map(str, jobs)) for jobs in cfg.plan)
    return build_and_load_cute_dsl_kernel(
        "sm120_nvfp4_gqa_decode",
        f"split_plan{plan}_mbar{int(cfg.stage_mbarriers)}",
        lambda: cute.compile(
            _split_launch,
            _fake(cutlass.BFloat16, (cute.sym_int(), HQ, D), 16),
            _fake(cutlass.Uint8, (cute.sym_int(), PAGE_BYTES), 16),
            _fake(
                cutlass.Int32,
                (cute.sym_int(), cute.sym_int()),
                4,
                use_32bit_stride=True,
            ),
            _fake(cutlass.Int32, (cute.sym_int(),), 4),
            _fake(cutlass.BFloat16, (cute.sym_int(), HQ, D), 16),
            _fake(cutlass.Float32, (cute.sym_int(), G, D), 16),
            _fake(cutlass.Float32, (cute.sym_int(), G, 2), 16),
            one,
            one,
            one,
            make_fake_stream(use_tvm_ffi_env_stream=True),
            cfg,
            options="--enable-tvm-ffi",
        ),
        extra_key_files=(__file__,),
    )


@functools.cache
def _build_merge(device: torch.device):
    from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel

    one = cutlass.Int32(1)
    return build_and_load_cute_dsl_kernel(
        "sm120_nvfp4_gqa_decode",
        "merge",
        lambda: cute.compile(
            _merge_launch,
            _fake(cutlass.Float32, (cute.sym_int(), G, D), 16),
            _fake(cutlass.Float32, (cute.sym_int(), G, 2), 16),
            _fake(cutlass.Int32, (cute.sym_int(),), 4),
            _fake(cutlass.BFloat16, (cute.sym_int(), HQ, D), 16),
            one,
            one,
            one,
            one,
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        ),
        extra_key_files=(__file__,),
    )
