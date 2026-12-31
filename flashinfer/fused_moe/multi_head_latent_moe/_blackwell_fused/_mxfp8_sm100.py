# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Grouped MXFP8 SwiGLU with on-chip requantization and full FP32 FC2 reductions."""

import cutlass  # noqa: I001 - Keep CuTe before CUDA bindings.
import cutlass.cute as cute  # noqa: PLR0402 - Repository CuTe import convention.
from cutlass.cute.nvgpu import cpasync, tcgen05
import cuda.bindings.driver as cuda
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ._primitives import (
    _asm,
    arrive_cluster_barrier,
    ld_shared_u32,
    shared_address,
    st_shared_v4_u32,
    tcgen05_fence_after,
    tcgen05_fence_before,
)

from ._primitives import (
    _acquire_smem,
    _bar_address,
    _cluster_acquire,
    _copy_sf,
    _descriptor,
    _done,
    _load_words,
    _notify,
    _read_acc,
    _release_smem,
    _take,
    _transfer,
    _tree_max,
)
from ._primitives import GROUPED_MXFP8_EXPERTS_PER_WARP as _EXPERTS_PER_WARP
from ._combine import write_pair_oai_int8_b64_bf16

# The two scale buffers and their alignment occupy 32 TMEM columns.
_SCALE_COLUMNS = 32
_TMEM_COLUMNS = 512
_DUAL_ACC_PANELS = 16
_BORROW_PANELS = 16
_M = 128
_K_BYTES = 128
_A_BYTES = _M * _K_BYTES
_SF_BYTES = 512
_DEFAULT_PAYLOAD = 225 * 1024
_MAX_PAYLOAD = 226 * 1024
_MIN_X_CACHE = 7
# The unrolled N96 tail keeps one set of descriptors per full K128
# strip. Above this depth two reader groups leave more registers for MMA.
_NARROW_THREE_GROUP_STRIPS = 8
_FIFO_PANELS = 4
_SHORT_FIFO_PANELS = 6
_DEEP_FIFO_PANELS = 8
_DEEP_X_CACHE = 6
# A fourth quartet of Z occupies shared memory. After two more
# pairs the oldest deferred panels must reclaim the high accumulator.
_MAX_BORROW_PAIRS = 10
# The first sixteen Z strips fit without reclaiming scale columns.
# Six N192 stages plus 136 KiB of Z and 9 KiB of Z scales fit up to
# eighteen strips. Beyond that, N128 frees 64 accumulator columns.
_FULL_DOWN_STRIPS = 16
_MAX_N192_STRIPS = 18
_COMPACT_DOWN_N = 128
# Each compact stage holds two K128 strips and both scale atoms.
_COMPACT_DOWN_STAGES = 5
# With up to eighteen strips the compact Z layout admits another
# K256 weight stage. A short X sweep also fits with this ring depth.
_BALANCED_STAGES = 6
_TAIL_SF_ATOMS = 4
_TAIL_GAP = _TAIL_SF_ATOMS * 4
_PAIR_CACHE_STAGES = 6
_SLOT_BITS = 4
_SLOT_MASK = (1 << _SLOT_BITS) - 1
_MIN_STREAM_STRIPS = 8
# Long N96 epilogues and four-reader CTAs both limit register headroom
# for unrolled X loads. Stream their inner strips sooner.
_MIN_COMPACT_STREAM_STRIPS = 4
# Pair full FC1 sweeps once a warpgroup can no longer hide repeated X loads.
_MIN_PAIRED_STRIPS = 39
_MIN_BORROW_STRIPS = 40
_STREAM_STAGES = 7
_MULTICAST_STAGES = 8
_SW32_DESC = (-2 << 61) | (1 << 46) | (16 << 32)
_SW64_DESC = (-4 << 61) | (1 << 46) | (32 << 32)
_SW128_DESC = (2 << 61) | (1 << 46) | (64 << 32)
_META_SLOTS = 8
_META_SHIFT = _META_SLOTS.bit_length() - 1
assert _META_SLOTS == (1 << _META_SHIFT)
_MIN_PAIRED_WAVES = 6
_PAIR_TILES_PER_EXPERT = 8
_SINGLE_TAIL_WAVES = 2
_EVICT_FIRST = 0x12F0000000000000
_EVICT_LAST = 0x14F0000000000000
_EVICT_NORMAL = 0x1000000000000000
# Limit the high-priority window to leave L2 capacity for expert weights.
_X_REUSE_STRIPS = (544 * 1024) // _A_BYTES
_PAIRED_REUSE_STRIPS = (608 * 1024) // _A_BYTES
_DOWN_PREFETCH_DISTANCE = 9
_PAIRED_DOWN_PREFETCH_DISTANCE = 16
_DOWN_PREFETCH_CLUSTERS = 8
_OAI_FC1_PREFETCH_DISTANCE = 6
_OAI_FC1_TO_FC2_PREFETCH = 4
_OAI_FC2_PREFETCH_DISTANCE = 6
_OAI_PREFETCH_CLUSTERS = 4
_OAI_HALF_ALPHA_BITS = 0x3F59DB23  # FP32 0.851
_OAI_LIMIT_BITS = 0x40E00000  # FP32 7.0
_OAI_MIN_SCALE = 127 - 22
# Consume this many pairs before fetching the second half of the group.
_STAGED_TAIL_PAIRS = 12
_E4M3_ROUND_BIAS = 0x7FFFFF - 0x600000


@dsl_user_op
def _tcgen05_gemm(acc, a, b, sa, sb, accumulate, byte, ts, n, *, loc=None, ip=None):
    """M256 K32 block-scaled MMA. A may reside in TMEM."""
    # N is encoded in units of eight at bit 17, including the runtime N96 tail.
    desc = n * (1 << 14) + ((1 << 28) | (1 << 23) | (byte << 29) | (byte << 4))
    bank = (byte << 30) if byte < 2 else (byte - 4) << 30
    source = "[$1]" if ts else "$1"
    _asm(
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; "
        f"tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale.scale_vec::1X "
        f"[$0], {source}, $2, $6, [$3], [$4], p; }}",
        "r,r,l,r,r,r,r" if ts else "r,l,l,r,r,r,r",
        acc,
        a,
        b,
        sa | Int32(bank),
        sb | Int32(bank),
        Int32(accumulate),
        Int32(desc),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _flush_tid(*, loc=None, ip=None):
    # Recompute the row at drain time to keep address registers out of the FIFO loop.
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %tid.x;",
            "=r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _swiglu_pack(
    values, scale, gap=0, taper=False, release=None, *, oai=False, staged=False,
    clip_up=False, loc=None, ip=None
):
    # Packed FP32 pairs: with p = g*up and t = tanh(g/2), 2*silu(g)*up = p + p*t.
    # The factor two is absorbed by the block scale (1/896 and 2^(126-e)).
    code = [
        "{ .reg .f32 h<32>, peak<32>, fac, inv, ta, tb, aa, ab;",
        ".reg .b32 bits, p<8>, sf<1>; .reg .b64 pair, factor, gx2, ux2, px2, ax2, half2;",
        ".reg .b16 small<2>; .reg .pred iszero;",
        "mov.b64 half2, 0x3f0000003f000000;",
    ]
    # Consume the first group while the next group is still in TMEM.
    # All groups share one 32-value scale, even with split loads.
    if gap:
        code.insert(1, ".reg .f32 gate<32>, up<32>;")
    if oai:
        # OAI clips the positive side of gate only. Keep the two final
        # products separate to preserve the FP32 rounding before encoding.
        code.insert(1, ".reg .f32 ga, gb, ua, ub; .reg .b64 slope2, one2;")
        code.extend(
            [
                f"mov.b64 slope2, 0x{_OAI_HALF_ALPHA_BITS:08x}{_OAI_HALF_ALPHA_BITS:08x};",
                "mov.b64 one2, 0x3f8000003f800000;",
            ]
        )
        upper = f"0f{_OAI_LIMIT_BITS:08x}"
        lower = f"0f{_OAI_LIMIT_BITS | 0x80000000:08x}"
    start = 0
    for i in range(0, 32, 2):
        if gap:
            fetch = i in (0, _STAGED_TAIL_PAIRS) if staged else i == start
            if fetch:
                # The previous activated pairs each occupy one register. The
                # staged path can fetch the second half while still processing
                # the first. Address it by the load cursor, not the pair index.
                begin = start
                chunk = max(4, (32 - i) // 2) if taper and not staged else 16
                start += chunk
                for name, offset in (("gate", begin), ("up", gap + begin)):
                    regs = ",".join(f"{name}{k}" for k in range(begin, start))
                    code.append(f"tcgen05.ld.sync.aligned.32x32b.x{chunk}.b32 {{{regs}}}, [$9+{offset}];")
                code.append("tcgen05.wait::ld.sync.aligned;")
                # When each warp reads one group, release the accumulator
                # while this warp finishes its final activation group.
                if start == 32 and release is not None:
                    code.append(
                        "{ .reg .pred issue; tcgen05.fence::before_thread_sync; "
                        "elect.sync _|issue, 0xffffffff; "
                        "@issue mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [$10]; }"
                    )
            g0, g1 = f"gate{i}", f"gate{i + 1}"
            u0, u1 = f"up{i}", f"up{i + 1}"
        else:
            g0, g1 = "$" + str(9 + i), "$" + str(10 + i)
            u0, u1 = "$" + str(41 + i), "$" + str(42 + i)
        if oai:
            code.extend(
                [
                    # The positive limit preserves each Up sign when clipping its magnitude.
                    f"min.f32 ga, {g0}, {upper}; min.f32 gb, {g1}, {upper};",
                    (
                        f"min.xorsign.abs.f32 ua, {u0}, {upper}; min.xorsign.abs.f32 ub, {u1}, {upper};"
                        if clip_up
                        else f"max.f32 ua, {u0}, {lower}; max.f32 ub, {u1}, {lower}; "
                        f"min.f32 ua, ua, {upper}; min.f32 ub, ub, {upper};"
                    ),
                    "mov.b64 gx2, {ga,gb}; mov.b64 ux2, {ua,ub};",
                    "mul.rn.f32x2 ax2, gx2, slope2; add.rn.f32x2 ux2, ux2, one2;",
                    "mov.b64 {aa,ab}, ax2; tanh.approx.f32 ta, aa; tanh.approx.f32 tb, ab;",
                    "mov.b64 ax2, {ta,tb}; fma.rn.f32x2 ax2, ax2, half2, half2;",
                    "mul.rn.f32x2 px2, gx2, ax2; mul.rn.f32x2 pair, px2, ux2;",
                    f"mov.b64 {{h{i},h{i + 1}}}, pair;",
                ]
            )
            continue
        code.extend(
            [
                f"mov.b64 gx2, {{{g0},{g1}}}; mov.b64 ux2, {{{u0},{u1}}};",
                "mul.rn.f32x2 px2, gx2, ux2; mul.rn.f32x2 ax2, gx2, half2;",
                "mov.b64 {aa,ab}, ax2; tanh.approx.f32 ta, aa; tanh.approx.f32 tb, ab; mov.b64 ax2, {ta,tb};",
                f"fma.rn.f32x2 pair, px2, ax2, px2; mov.b64 {{h{i},h{i + 1}}}, pair;",
            ]
        )
    ops, peak = _tree_max([f"h{i}" for i in range(32)])
    code.extend(ops)
    if oai:
        # 448 = 1.75 * 2^8. Bias the raw bits to carry into the exponent
        # only above 1.75, preserving equality and flooring even zero blocks.
        code.extend(
            [
                f"mov.b32 bits, {peak}; add.u32 bits, bits, {_E4M3_ROUND_BIAS};",
                "shr.u32 bits, bits, 23; sub.s32 bits, bits, 8;",
                f"max.s32 sf0, bits, {_OAI_MIN_SCALE};",
                "sub.u32 bits, 254, sf0; shl.b32 bits, bits, 23; mov.b32 inv, bits;",
            ]
        )
    else:
        # Round the scale upward to a power of two. Encode a zero block
        # with a zero scale and explicitly zero its normalized values.
        code.extend(
            [
                f"mul.f32 fac, {peak}, 0f3a924925;",
                f"setp.eq.f32 iszero, {peak}, 0f00000000;",
                "mov.b32 bits, fac; add.u32 bits, bits, 0x7fffff;",
                "shr.u32 bits, bits, 23; max.u32 sf0, bits, 1; min.u32 sf0, sf0, 254;",
                "sub.u32 bits, 253, sf0; shl.b32 bits, bits, 23; mov.b32 inv, bits;",
                "@iszero mov.u32 sf0, 0; @iszero mov.f32 inv, 0f00000000;",
            ]
        )
    code.append("mov.b64 factor, {inv,inv};")
    for i in range(0, 32, 2):
        pair = f"{{h{i},h{i + 1}}}"
        code.append(f"mov.b64 pair, {pair}; mul.rn.f32x2 pair, pair, factor; mov.b64 {pair}, pair;")
        code.append(f"cvt.rn.satfinite.e4m3x2.f32 small{i // 2 % 2}, h{i + 1}, h{i};")
        if i % 4 == 2:
            code.append(f"mov.b32 p{i // 4}, {{small0,small1}};")
    code.append("st.shared.b8 [$8], sf0;")
    code.extend(f"mov.b32 ${i}, p{i};" for i in range(8))
    code.append("}")
    ty = T.i32()
    operands = (scale, values) if gap else (scale, *values)
    if release is not None:
        assert gap
        operands += (release,)
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 8),
        [v.ir_value(loc=loc, ip=ip) for v in operands],
        " ".join(code),
        "=r," * 8 + "r" + (",r" if gap else ",f" * 64) + (",r" if release is not None else ""),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip)) for i in range(8))


@cute.jit
def _store_z(values, data, ztm, tile, ts: cutlass.Constexpr):
    if tile < ts:
        _asm(
            "tcgen05.st.sync.aligned.32x32b.x8.b32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8}; "
            "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;",
            "r,r,r,r,r,r,r,r,r",
            ztm,
            *values,
        )
    else:
        st_shared_v4_u32(data, values[0], values[1], values[2], values[3])
        st_shared_v4_u32(data ^ 16, values[4], values[5], values[6], values[7])


@dsl_user_op
def _read_16rows(addr, *, loc=None, ip=None):
    # Each lane receives two rows at a separation of 16, and either
    # the low or high 16-column half of each 32-column interval.
    ty = T.f32()
    code = []
    for part in range(4):
        regs = ",".join("$" + str(16 * part + j) for j in range(16))
        base = 64 + part // 2
        code.append(f"tcgen05.ld.sync.aligned.16x32bx2.x16.b32 {{{regs}}}, [${base}+{32 * (part % 2)}], 16;")
    code.append("tcgen05.wait::ld.sync.aligned;")
    result = llvm.inline_asm(
        llvm.StructType.get_literal([ty] * 64),
        [v.ir_value(loc=loc, ip=ip) for v in (addr, addr + (16 << 16))],
        " ".join(code),
        "=f," * 64 + "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(ty, result, [i], loc=loc, ip=ip)) for i in range(64))


@dsl_user_op
def _write_pair(values, p_lo, p_hi, out, rows, cols, width, evict=False, direct=False, *, loc=None, ip=None):
    code = [
        "{ .reg .f32 x, y; .reg .b64 f, xy; .reg .pred alive; .reg .b32 v<32>;",
    ]
    for row in range(2):
        if not direct:
            code.append(f"mov.b64 f, {{${row},${row}}};")
        for i in range(16 * row, 16 * row + 16):
            if direct:
                # Combine applies the route probability after the BF16 conversion.
                code.append(f"cvt.rn.bf16x2.f32 v{i}, ${6 + 2 * i}, ${5 + 2 * i};")
                continue
            code.append(
                f"mov.b64 xy, {{${5 + 2 * i},${6 + 2 * i}}}; mul.rn.f32x2 xy, xy, f; "
                f"mov.b64 {{x,y}}, xy; cvt.rn.bf16x2.f32 v{i}, y, x;"
            )
    policy = ".L2::evict_first" if evict else ""
    for row in range(2):
        code.append(f"setp.gt.s32 alive, $3, {16 * row};")
        for z in range(2):
            regs = ",".join(f"v{16 * row + 8 * z + h}" for h in range(8))
            test = "" if not z else "setp.gt.and.s32 alive, $4, 32, alive; "
            code.append(
                test
                + f"@alive st.global.L1::no_allocate{policy}.v8.b32 [$2+{32 * row * width + 64 * z}], {{{regs}}};"
            )
    code.append("}")
    _asm(
        " ".join(code),
        "f,f,l,r,r" + ",f" * 64,
        p_lo,
        p_hi,
        out,
        rows,
        cols,
        *values,
        loc=loc,
        ip=ip,
    )


# Queue metadata stays within the CTA. Only the inter-CTA ticket exchange
# and overwriting the X scales with generic stores need cluster acquire.
@cute.jit
def _queue_wait(bar, phase):
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
        "done, [$0], $1; @!done bra.uni retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


# This loop observes async completion. TCGEN05 operations are
# ordered by their explicit fences. The X scale and Z stores cross
# from generic to async via proxy release and acquire at the two ends.
@cute.jit
def _wait(bar, phase):
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra.uni retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


class GroupedMxfp8Sm100:
    """One or two CTA pairs share a weight stream and keep both projections on chip.

    FC1 emits 96 or 128 gate/up pairs per full panel. The consumer warpgroups
    quantize activations in groups of 32 and hold back the last panels until
    FC1 releases their shared storage. FC2 traverses I in a single
    reduction before weighting and a single BF16 store.
    """

    def __init__(
        self,
        dim: int,
        inter_dim: int,
        cluster: int = 2,
        *,
        segmented: bool = False,
        oai: bool = False,
        direct_down: bool = False,
        interleave_fc1: bool = False,
        wide_tail: bool = False,
        staged_tail: bool = False,
        read_next: bool = False,
        reuse_scales: bool = False,
        split_fc1: bool = False,
        queue_grain: bool = False,
        edge_down: bool = False,
        early_tail: bool = False,
        clip_up: bool = False,
        out_int8: bool = False,
    ):
        if oai and ((dim, inter_dim) != (512, 2048) or cluster != 2 or not segmented):
            raise ValueError("OAI MXFP8 requires D=512, I=2048, cluster=2 and segmented expert ends")
        self.oai = oai
        if direct_down and not oai:
            raise ValueError("Direct down projection requires the OAI layout")
        self.direct_down = direct_down
        if interleave_fc1 and not oai:
            raise ValueError("Interleaved FC1 requires the OAI layout")
        self.interleave_fc1 = interleave_fc1
        if wide_tail and not interleave_fc1:
            raise ValueError("Wide tail requires interleaved FC1")
        self.wide_tail = wide_tail
        if staged_tail and not wide_tail:
            raise ValueError("staged-tail requires wide_tail")
        self.staged_tail = staged_tail
        if split_fc1 and not staged_tail:
            raise ValueError("split-fc1 requires staged_tail")
        self.split_fc1 = split_fc1
        if queue_grain and not split_fc1:
            raise ValueError("queue-grain requires split_fc1")
        self.queue_grain = queue_grain
        if edge_down and not split_fc1:
            raise ValueError("edge-down requires split_fc1")
        self.edge_down = edge_down
        if early_tail and not split_fc1:
            raise ValueError("early-tail requires split_fc1")
        self.early_tail = early_tail
        if clip_up and not split_fc1:
            raise ValueError("clip-up requires split_fc1")
        self.clip_up = clip_up
        if out_int8 and not (direct_down and edge_down and dim == 512):
            raise ValueError("out_int8 requires direct_down, edge_down, and D=512")
        self.out_int8 = out_int8
        self.segmented = segmented
        self.dim = dim
        self.inter_dim = inter_dim
        self.n = GroupedMxfp8Sm100.panel_width(dim, inter_dim)
        self.half = self.n // 2
        self.group_pitch = 64 if interleave_fc1 else 32
        self.gate_gap = 32 if interleave_fc1 else self.half
        self.groups = self.half // 32
        if cluster not in (2, 4):
            raise ValueError("Expected one or two CTA pairs")
        self.cluster = cluster
        self.wide = None
        self.tile_shift = (_M * cluster).bit_length() - 1
        self.panel_mask = (1 << cluster) - 1
        self.weight_senders = 0b11

        # One contiguous K reduction per panel, including the final N96 tail.
        self.fc1_steps = (inter_dim + self.half - 1) // self.half
        self.down_n = GroupedMxfp8Sm100.down_panel_width(self.n, dim, inter_dim)
        self.down128 = self.down_n != self.n
        self.extended = inter_dim > _FULL_DOWN_STRIPS * _K_BYTES
        self.fc2_steps = (dim + self.down_n - 1) // self.down_n
        self.xt = (dim + 127) // 128
        self.zt = (inter_dim + 127) // 128
        self.zslots = self.zt
        self.x_atoms = ((dim + 255) // 256) * 2
        self.b1 = self.fc1_steps * self.xt
        self.b2 = self.fc2_steps * self.zt
        self.steps = self.fc1_steps + self.fc2_steps
        limit = _MIN_BORROW_STRIPS if self.fc1_steps >= _BORROW_PANELS else _MIN_PAIRED_STRIPS
        self.long_reduction = self.xt >= limit or bool(inter_dim % self.half)
        # A steady-state X loop can hide reuse of one accumulator. At
        # the dual-slot limit this frees six TMEM strips for Z and
        # keeps a seventh weight stage, without unrolling the K sweep.
        streaming_x = self.xt >= 2 * _MIN_X_CACHE + _MIN_STREAM_STRIPS
        single = (
            self.n != 192
            or self.fc1_steps > _DUAL_ACC_PANELS
            or (streaming_x and self.fc1_steps >= _BORROW_PANELS)
        )
        self.acc_slots = 1 if single else 2

        # An N96 panel normally packs two K strips into a weight stage.
        # With a long sweep or a large Z FIFO, share FC2 and select N96 in
        # the MMA descriptor to bound code size and register pressure.
        half_panel = self.n == 192 and not self.down128 and dim % self.n == 96
        self.inline_tail = half_panel and (self.extended or self.long_reduction) and single
        self.down_tail = half_panel and not self.inline_tail
        self.gate_tail = inter_dim % self.half
        self.tail_pitch = _TMEM_COLUMNS - 2 * self.gate_tail
        self.mask_out = dim % self.down_n != 0 and not self.down_tail
        self.narrow_steps = (self.zt + 1) // 2
        # b2 counts physical K128 strips. Each N128 ticket consumes
        # two of them, including the overlapping last pair for odd K.
        down_tickets = self.narrow_steps if self.down128 else self.zt
        self.full_down = down_tickets * (self.fc2_steps - int(self.down_tail))
        self.strips = self.b1 + self.full_down + int(self.down_tail) * self.narrow_steps
        self.b_bytes = self.half * 128
        self.bs_bytes = 2 * _SF_BYTES
        self.down_bytes = self.down_n // 2 * _K_BYTES * (2 if self.down128 else 1)

        # A paired sweep delivers both accumulators back-to-back. Give
        # each 64-column slice a dedicated reader so the next pair
        # does not have to wait on a second read by the same warpgroup.
        narrow_pressure = self.down_tail and inter_dim // _K_BYTES > _NARROW_THREE_GROUP_STRIPS
        parallel_read = self.long_reduction and not narrow_pressure
        self.consumer_groups = self.groups if single or parallel_read else 2
        self.weight_warp = 4 * self.consumer_groups
        self.mma_warp = self.weight_warp + 1
        self.work_warp = self.mma_warp + 1
        self.pair_arrivals = 2 * self.weight_warp
        self.sfa = self.acc_slots * self.n
        self.sfb = self.sfa + 8
        self.z_col = self.sfa + _SCALE_COLUMNS
        self.ts = (_TMEM_COLUMNS - self.z_col) // (_K_BYTES // 4)
        self.ts_shift = 0
        self.share_x_scales = False
        self.front_bytes = 0
        self.sf_slots = 2
        # Defer the last panels until X is dead. The deferred strips
        # overlap the X buffer and, for a long reduction, its scales.
        self.hold_panels = _FIFO_PANELS
        # With a short K sweep the second accumulator hides a large
        # fraction of the panel readout. Defer two more panels when the
        # shared part of Z can sustain the X ring during that readout.
        if self.n == 192 and single and self.xt <= 2 * _MIN_X_CACHE and self.zt - self.ts >= _DEEP_X_CACHE:
            self.hold_panels = _SHORT_FIFO_PANELS
        if self.n == 256:
            if self.zt <= self.ts + 1:
                self.ts = self.zt - 1
                self.hold_panels = 1
            else:
                # Only strips beyond the TMEM prefix need FIFO storage.
                self.hold_panels = min(self.hold_panels, self.zt - self.ts)
                shared = self.x_atoms * _SF_BYTES // _A_BYTES
                self.zslots -= shared
                self.share_x_scales = shared > 0
        # Only fully deferred strips can hold X through the last FC1
        # panel. A six-panel FIFO may start in the middle of a strip.
        committed = inter_dim - self.hold_panels * self.half
        self.overlap = self.zslots - (committed + _K_BYTES - 1) // _K_BYTES
        self.direct_panels = self.ts * _K_BYTES // self.half
        assert self.direct_panels * self.half == self.ts * _K_BYTES

        # Use uncommitted storage for a pinned prefix of X. Stream
        # the remaining K columns through a circular buffer.
        # Reserve at least the input ring, then spend excess SMEM on B
        # stages. Account for the payload and scale panel of each stage.
        zslots = self.zslots - self.ts - self.overlap
        xring = 2 if self.n == 256 else 3
        if self.oai:
            # The four X strips fit exactly in the deferred Z region.
            # Reserve all four before sizing the weight ring so that every
            # FC1 panel can read the same X in increasing K order.
            xring = self.xt
        scales = (self.zt + self.x_atoms) * _SF_BYTES
        # Preserve enough storage for the initial X cache. In particular
        # a full ring of eight weight transfers is useful only if seven
        # complete input slots also fit before activation stores begin.
        # Longer reductions with a 96-byte X tail benefit from keeping
        # that tail in SMEM over spending its space on another B stage.
        stage_size = self.b_bytes + self.bs_bytes
        reserve = (zslots + xring) * _A_BYTES + scales
        cache_space = max(zslots + xring, _MIN_X_CACHE) * _A_BYTES + scales
        # Avoid upgrading the alignment of a shared 32-byte suffix to
        # the TMEM vector-load alignment for longer activation sequences.
        keep_tail = (dim % 128 == 96 and self.xt > 7 and self.fc1_steps > 10) or (
            dim % 128 == 32 and self.fc1_steps > 12
        )
        if self.acc_slots == 2 and not keep_tail and cache_space + 8 * stage_size <= _MAX_PAYLOAD:
            payload = _MAX_PAYLOAD
            self.stages = 8
        else:
            payload = _MAX_PAYLOAD if self.acc_slots == 1 else _DEFAULT_PAYLOAD
            self.stages = min(7, (payload - reserve) // stage_size)
        available = payload - self.stages * stage_size
        available -= (self.zslots - self.ts) * _A_BYTES + (self.zt + self.x_atoms) * _SF_BYTES
        x_slots = min(self.xt, available // _A_BYTES + self.overlap)
        if self.acc_slots == 1 and not self.oai:
            # Keep the streaming schedule even when the first panel fits.
            # Z will reclaim input slots as the hidden reduction advances.
            x_slots = min(x_slots, self.xt - 1)
        self.pin_xs = False
        self.xs_tail = 0
        self.tail_start = self.zt
        self.tail_sm = 0
        self.front_split = self.down128 and self.long_reduction
        self.short_compact = self.down128 and self.xt <= 2 * _DEEP_X_CACHE
        self.first_full_strip = self.ts + int(self.front_split)
        self.tail_groups = (self.n - self.down_n) // 8
        if self.extended:
            assert single and self.n == 192 and not self.gate_tail
            self.sf_slots = 1
            # FC2 can read Z in the space between its accumulator and
            # the scales, then skip SFA and SFB for the final 64 values.
            if self.down128:
                tail_width = (self.n - self.down_n + _TAIL_GAP) * 4
                self.tail_start = (inter_dim - tail_width + _K_BYTES - 1) // _K_BYTES
                self.stages = _BALANCED_STAGES if self.zt <= _MAX_N192_STRIPS else _COMPACT_DOWN_STAGES
            else:
                # N192 only has the space above SFB. Keep the low half
                # of a full final strip in a compact SW64 allocation.
                self.tail_start = self.zt - 1
                self.tail_sm = max(0, inter_dim // 32 - self.tail_start * 4 - 2)
                assert self.tail_sm in (0, 2)
                z_bytes = (self.tail_start - self.ts) * _A_BYTES + self.tail_sm * 32 * _M
                self.stages = min(_STREAM_STAGES, (payload - z_bytes - self.zt * _SF_BYTES) // stage_size)

            # Preserve six X slots for the reverse pass. If pinning the
            # last XS vector in the scale gap buys one stage, use ZS as
            # its staging area until the first FC1 accumulator is ready.
            reserved = _DEEP_X_CACHE * _A_BYTES
            if self.front_split:
                # Pack the first shared Z strip into a SW64 tile and
                # the 16 columns above SFB. Leave those columns free
                # when placing the tail and keep four X slots live.
                self.front_bytes = 64 * _M
                self.tail_sm = max(0, inter_dim // 32 - self.tail_start * 4 - self.tail_groups)
                # A lone K32 fragment cannot fill a SW64 tile. Keep the
                # preceding strip in shared memory and shift the TMEM tail.
                if self.tail_sm == 1:
                    self.tail_start += 1
                    self.tail_sm = 0
                assert self.tail_sm in (0, 2)
                reserved += self.front_bytes
            debt = _STREAM_STAGES * stage_size + reserved + scales - payload
            if not self.front_split and 0 < debt <= _TAIL_SF_ATOMS * _SF_BYTES:
                self.xs_tail = _TAIL_SF_ATOMS
                scales -= self.xs_tail * _SF_BYTES
            self.up_stages = min(_STREAM_STAGES, (payload - reserved - scales) // stage_size)
            # With a short X sweep, sharing the N192 ring across the
            # projections avoids a full drain at the phase boundary.
            if not self.down128 and self.xt <= 2 * _MIN_X_CACHE:
                self.up_stages = self.stages
            elif self.short_compact:
                # Trade one weight stage for one more resident X strip.
                self.up_stages = _BALANCED_STAGES
            available = payload - self.up_stages * stage_size - scales - self.front_bytes
            pool = min(self.zt - self.ts - 1, available // _A_BYTES)
            self.zslots = self.ts + pool
            self.share_x_scales = True

            # Do not overwrite X until its final sweep. Grow the register
            # FIFO in pairs so both reader groups have the same depth.
            if self.short_compact or (self.xt <= 2 * _MIN_X_CACHE and self.zt - self.zslots > 3):
                xring = 2
            self.hold_panels = _SHORT_FIFO_PANELS
            while True:
                committed = inter_dim - self.hold_panels * self.half
                self.overlap = self.zslots - (committed + _K_BYTES - 1) // _K_BYTES
                if self.overlap >= xring:
                    break
                self.hold_panels += 2
            x_slots = self.overlap
        elif self.n == 192 and single and self.x_atoms * _SF_BYTES >= _A_BYTES:
            # The FIFO covers the last three Z strips. The final one can
            # replace part of XS after all FC1 scale reads are complete.
            pool = _DEEP_X_CACHE
            self.stages = _STREAM_STAGES
            self.zslots = min(self.zt, self.ts + pool)
            x_slots = pool - (self.zslots - self.ts) + self.overlap
            # If one more KiB is needed, keep the final two XS atoms in
            # the eight TMEM columns between SFB and the resident Z prefix.
            self.pin_xs = pool * _A_BYTES + scales + self.stages * stage_size > payload
            self.share_x_scales = self.zslots < self.zt or self.pin_xs
        # Short N192 sweeps need a head start on FC2 weights when
        # the shared ring can no longer hold all seven stages.
        self.prefetch_down = (
            self.long_reduction
            or self.down128
            or (self.extended and self.xt <= 2 * _MIN_X_CACHE and self.stages < _STREAM_STAGES)
        )
        assert self.stages >= 3
        self.resident = x_slots == self.xt
        self.snake = not self.resident
        self.late = self.overlap if self.resident else 0
        if self.resident:
            # Release each shared X slot as soon as the final FC2 panel has read it.
            self.early_pins = self.xt - self.late
            retire = [0] * self.zt
            for r in range(1, self.overlap + 1):
                g = min(inter_dim // 32, (self.zslots - self.overlap + r) * 4) - 1
                retire[g // 4] |= 1 << r
            self.retire = tuple(retire)
        assert self.down128 or not self.mask_out or self.inline_tail or dim % 64 == 0
        self.suffix = 0
        self.x_tmem = 0
        self.cache_len = self.xt
        self.x_transfers = 0
        self.pool = self.flip = 0
        self.stream_strips = 0
        # Each quartet uses one forward scan (0, 2) and one reverse scan
        # (1, 3). Finish a triplet as (0, 2), (1) and a pair as (0, 1).
        self.pair_fc1 = self.n == 192 and self.snake and self.long_reduction
        self.pairs = self.fc1_steps // 2 if self.pair_fc1 else 0
        if self.extended:
            # Bound the register FIFO. A whole number of quartets can
            # transition to single scans in either direction.
            self.pairs = min(self.pairs, _MAX_BORROW_PAIRS)
        self.close_pair = self.fc1_steps == 2 * self.pairs and self.fc1_steps % 4 == 2
        self.reordered = 2 * self.pairs - 2 if self.close_pair else 2 * self.pairs + self.pairs % 2
        self.full_pairs = self.pairs - int(self.gate_tail != 0)
        self.x_panels = self.fc1_steps - self.pairs

        # A short scan uses the same two accumulators consecutively.
        # When Z needs the upper columns, finish with the low slot only.
        use_upper = self.n == 192 and self.acc_slots == 1
        self.borrow = use_upper and self.pair_fc1
        self.short_swap = use_upper and not self.pair_fc1
        self.acc_pitch = _TMEM_COLUMNS - self.n if use_upper else self.n
        self.smem_first = self.direct_panels
        if use_upper:
            self.direct_panels = (self.acc_pitch - self.z_col) // (self.half // 4)
        self.swap_end = 0
        if self.short_swap:
            # Keep both release phases even across tasks. When the first
            # FIFO pop reads the upper slot, its paired panel uses the
            # lower slot, so the pop can reclaim the upper columns.
            pop = self.direct_panels + self.hold_panels
            self.swap_end = (pop + 3) // 4 * 4
            assert self.swap_end - pop in (0, 2) and self.snake
        if self.gate_tail:
            # A final 32-pair panel fits above the first four FIFO pops.
            assert self.borrow and self.close_pair and self.gate_tail == 32
            assert self.z_col + (self.direct_panels + 4) * (self.half // 4) <= self.tail_pitch
        self.defer_strip = False
        self.overflow_group = -1
        self.overflow_col = 0
        self.smem_stop = self.smem_first
        if self.borrow:
            # Each complete quartet uses two scans. In the final pair read
            # the upper accumulator first so its columns can receive the
            # oldest packets from the FIFO while the other tile drains.
            retired = 2 * (self.full_pairs - 1)
            # Leave the last packet in the FIFO until the final pair has
            # started. The other packets cover one, three or four panels.
            sm_panels = min(4, retired - self.smem_first - 1)
            assert sm_panels in (1, 3, 4)
            self.smem_stop += sm_panels
            self.defer_strip = sm_panels == 4 and not self.extended
            # With three panels, keep the trailing K32 in TMEM and let
            # X retain the third strip until FC1 has finished using it.
            sm_strips = (sm_panels * self.half + _K_BYTES - 1) // _K_BYTES - int(sm_panels == 3)
            if self.front_split:
                assert self.xs_tail == 0 and sm_strips == 3 and self.sfb + 8 <= self.z_col - 16
                assert self.inter_dim // 32 - self.tail_start * 4 - self.tail_sm <= self.tail_groups
                sm_strips -= 1
            self.hold_panels = retired - self.direct_panels - sm_panels
            self.overlap = self.zslots - self.ts - sm_strips
            x_slots = pool - sm_strips
            if sm_panels >= 3 and not self.extended:
                # Three panels fill two SMEM strips plus one 32-column group.
                # Keep the latter in the gap above SFB. A pinned XS tail
                # needs the other eight columns, so reuse the SFB slot.
                self.overflow_group = (self.ts + 2) * 4
                self.overflow_col = self.z_col - 8 - 8 * int(self.pin_xs)
                if self.pin_xs:
                    self.sf_slots = 1
                assert self.sfb + 8 * self.sf_slots <= self.overflow_col
                assert self.overflow_group + 1 == (self.smem_stop - int(self.defer_strip)) * self.groups
            assert self.x_atoms * _SF_BYTES >= _A_BYTES
            assert 0 < self.overlap <= x_slots and (self.extended or self.stages == _STREAM_STAGES)
            assert self.direct_panels * self.half % _K_BYTES == 0
            assert self.smem_first * self.half == self.ts * _K_BYTES
            assert self.direct_panels + self.fc1_steps - retired <= self.smem_first
        if self.snake:
            # Even depths balance the two groups sharing each quartet.
            if self.pair_fc1 and not self.borrow:
                paired_depth = (self.fc1_steps - self.direct_panels) // 2 * 2
                self.hold_panels = min(_DEEP_FIFO_PANELS, paired_depth)
            if self.acc_slots == 2 and self.fc1_steps > 12 and self.stages < 7:
                self._pack_z_prefix(x_slots)
                payload = _MAX_PAYLOAD
            if self.cluster == 4 and self.pair_fc1 and not self.borrow:
                # Each pair returns its own multicast credit. A deeper B
                # ring hides the slower pair, at the cost of one X strip.
                x_slots = self._multicast_slots(x_slots)
                payload = _MAX_PAYLOAD
            self._plan_slots(x_slots)
        # Once the X scales occupy an entire strip, the single-slot
        # layout needs more L2 space for the return sweep over X.
        # Stream the consumed weights here and on the multicast path.
        full_scale_strip = self.x_atoms * _SF_BYTES >= _A_BYTES
        stream_fc1 = (self.cluster == 4 and streaming_x) or (use_upper and full_scale_strip)
        self.reuse_strips = _PAIRED_REUSE_STRIPS if stream_fc1 and self.pair_fc1 else _X_REUSE_STRIPS
        # The first bank is farthest from reuse on a long reverse sweep.
        self.first_hint = _EVICT_FIRST if self.cache_len >= self.reuse_strips + 2 * self.pool else _EVICT_LAST
        self.weight_hint = _EVICT_LAST if self.resident else _EVICT_NORMAL
        self.fc1_hint = _EVICT_FIRST if stream_fc1 else self.weight_hint

        # The register FIFO delays writes to the last Z strips until
        # the final FC1 read of X and its scales.
        self.delayed = (inter_dim - self.hold_panels * self.half) // 128
        # X slots alias only full SW128 strips. Skip a split Z strip
        # when computing their logical indices and retirement events.
        self.z_base = self.front_bytes - self.first_full_strip * _A_BYTES
        self.x_base = self.front_bytes + (self.zslots - self.ts - self.overlap) * _A_BYTES
        x_end = self.x_base + x_slots * _A_BYTES
        if self.extended:
            self.xs_base = x_end
            xs_end = x_end + (self.x_atoms - self.xs_tail) * _SF_BYTES
            # Align both weight rings at the ZS boundary. The FC1
            # ring may temporarily use space owned by the deferred Z.
            up_end = xs_end + self.up_stages * self.b_bytes
            down_end = (
                self.z_base
                + self.tail_start * _A_BYTES
                + self.tail_sm * 32 * _M
                + self.stages * self.down_bytes
            )
            self.zs_base = max(up_end, down_end)
            self.up_base = self.zs_base - self.up_stages * self.b_bytes
            self.b_base = self.zs_base - self.stages * self.down_bytes
        elif self.pin_xs:
            # XS has already been copied to TMEM by the time FC1 panel
            # zero publishes its accumulator, before any writes to ZS.
            self.xs_base = x_end
            self.zs_base = x_end + (self.x_atoms - 2) * _SF_BYTES
            self.b_base = self.zs_base + ((self.zt + 1) // 2) * (2 * _SF_BYTES)
            assert self.sfb + 8 * self.sf_slots <= self.z_col - 8
            assert self.zs_base >= self.z_base + self.zt * _A_BYTES
        elif self.share_x_scales:
            self.xs_base = x_end
            shared = self.zt - self.zslots - int(self.ts_shift > 0)
            self.b_base = x_end + max(shared * _A_BYTES, self.x_atoms * _SF_BYTES)
            self.zs_base = self.b_base + self.b_bytes * self.stages
        else:
            self.b_base = x_end
            self.xs_base = x_end + self.b_bytes * self.stages
            self.zs_base = self.xs_base + self.x_atoms * _SF_BYTES
        if self.pin_xs:
            self.bs_base = self.b_base + self.stages * self.b_bytes
        else:
            self.bs_base = self.zs_base + self.zt * _SF_BYTES
        if not self.extended:
            self.up_stages = self.stages
            self.up_base = self.b_base
        self.separate_weights = self.down128 or self.up_stages != self.stages
        assert self.up_stages >= self.stages
        self.storage = self.bs_base + self.up_stages * self.bs_bytes
        assert self.front_bytes <= self.x_base and xring <= x_slots and self.storage <= payload
        assert self.z_col + 8 * (self.ts * 4 + min(self.ts_shift, 2)) <= _TMEM_COLUMNS
        assert self.sfa + 4 * self.sf_slots <= self.sfb and self.sfb + 8 * self.sf_slots <= self.z_col
        assert self.xt <= self.x_atoms
        assert not self.borrow or self.x_tmem == 0
        stored_strips = self.tail_start - int(self.ts_shift > 0)
        assert self.b_base >= self.z_base + stored_strips * _A_BYTES + self.tail_sm * 32 * _M

        # A warpgroup handles one or two 32-wide blocks from each
        # panel. The FIFO is in issue order, which can differ from column
        # order. FC2 can start only on strips below the first pending group.
        counts = [0] * self.zt
        order = [[] for _ in range(self.consumer_groups)]
        for panel in range(self.fc1_steps):
            if self.consumer_groups == self.groups:
                chunks = tuple((w, w + 1) for w in range(self.groups))
            else:
                middle = 2 - panel % 2
                chunks = ((0, middle), (middle, self.groups))
            source = panel
            if panel < self.reordered:
                source = (panel & ~3) + 2 * (panel & 1) + ((panel >> 1) & 1)
            if self.borrow:
                queued = panel >= self.direct_panels and not self.smem_first <= panel < self.smem_stop
            else:
                queued = panel >= self.fc1_steps - self.hold_panels
            for wg, (lo, hi) in enumerate(chunks):
                for c in range(lo, hi):
                    g = source * self.groups + c
                    if g < inter_dim // 32 and (c + 1 == hi or (g + 1) % 4 == 0):
                        counts[g // 4] += 8
                    if queued:
                        order[wg].append(g)
        if self.borrow:
            # Exclude the packets already popped into the retired accumulator.
            order = [q[-self.hold_panels :] for q in order]
        assert all(len(q) == self.hold_panels * self.groups // self.consumer_groups for q in order)
        first = min(min(q) for q in order)
        if self.borrow:
            # Direct SMEM stores are published with the FIFO flush,
            # even if every packet in the borrowed tile has been popped.
            self.delayed = min(first // 4, self.ts)
            assert self.direct_panels * self.groups <= self.delayed * 4 <= self.ts * 4
        elif self.pair_fc1:
            self.delayed = first // 4
            assert first >= self.direct_panels * self.groups + self.ts_shift
        else:
            assert first >= (self.zslots - self.overlap) * 4 - 3
        counts = counts[: self.delayed] + [self.pair_arrivals]
        self.order0, self.order1 = tuple(order[0]), tuple(order[1])
        assert all(counts)
        self.z_counts = tuple(counts)
        if self.interleave_fc1:
            # One group per reader, with all X aliases confined to the deferred suffix.
            assert not self.snake and self.acc_slots == 1 and self.groups == self.consumer_groups == 4
            assert self.ts < self.delayed == self.fc1_steps - self.hold_panels and self.ts_shift == 0
        if self.snake and not self.pair_fc1:
            self._suffix_layout(x_slots)
            self._try_x_tmem(x_slots)

        # The nested, partially unrolled MMA loop needs opt-level 2 on CuTe DSL 4.8.1.
        # Delay the queue metadata read to limit register pressure at the N96 tail.
        self.late_meta = (
            self.oai
            or self.borrow
            or self.down128
            or (self.extended and (self.inline_tail or self.xt > 2 * _MIN_X_CACHE))
        )
        self.opt_level = 2 if self.stream_strips or (self.extended and self.late_meta) else 3

        self.early_z = (
            self.n == 192 and not self.pair_fc1 and self.fc1_steps <= 12 and self.hold_panels == _FIFO_PANELS
        )
        # The final FC1 accumulator release also retires all shared
        # reads of X. At this point flush the register-resident panels.
        # Expose them to the first down panel during the final SiLU.
        # Longer reductions or a deeper FIFO use a single flush after
        # the last panel and save a barrier on the first FC2 panel.
        if self.early_z:
            assert self.ts_shift == 0
            end = self.fc1_steps - 1
            first = max(4, end - (4 if self.snake else 3))
            groups = [[], []]
            for p in range(first, end):
                for c in range(3):
                    groups[int(c >= 2 - p % 2)].append(3 * p + c)
            self.flush0, self.flush1 = (tuple([-1] * (6 - len(q)) + q) for q in groups)
            assert len(self.flush0) == len(self.flush1) == 6
            self.delayed = (3 * first) // 4
            self.final_strip = (3 * end) // 4
            assert 3 <= self.delayed < self.final_strip < self.zt
            self.z_counts = self.z_counts[: self.delayed] + (self.pair_arrivals,)
        # Split the first and last K strips at an SFB atom boundary.
        # N192 reuses the upper accumulator as Z. Its full-width credit
        # must survive across FC1 and FC2 even when two readers start early.
        self.divide_down = self.borrow and not self.gate_tail and not self.down128
        if self.divide_down:
            assert self.consumer_groups == 3 and 0 < self.ts < self.zt
            assert not self.down_tail and self.overflow_group < 4 * (self.zt - 1)
        self.stagger_down = self.n == 256 and self.hold_panels == 1
        self.split_edges = self.stagger_down or self.divide_down
        if self.stagger_down:
            assert self.acc_slots == 1 and self.zt >= 3 and self.ts == self.zt - 1
            assert not (self.ts_shift or self.mask_out or self.down_tail or self.gate_tail)
            # The same issuer consumes both halves before staging new
            # scales. Reuse the scale addresses to limit register pressure.
            self.sf_slots = 1
        if read_next and not (self.oai and self.late_meta and not self.share_x_scales and not self.x_tmem):
            raise ValueError("read-next requires the OAI layout")
        self.read_next = read_next
        self.reuse_scales = reuse_scales
        if reuse_scales:
            if not self.oai:
                raise ValueError("FC1 scale reuse requires the OAI layout")
            assert self.resident and self.late == self.xt == 4 and self.sf_slots == 2
            assert not self.xs_tail and not self.pin_xs and self.sfb + 16 == self.z_col - 8
            # The first two atoms live between SFB and Z. The last two
            # reclaim the rolling FC2 A slots only after the corresponding
            # X reloads have waited for the previous task's last FC2 reads.
            self.fc1_scale_cols = (self.z_col - 8, self.z_col - 4, self.sfa, self.sfa + 4)
        if split_fc1:
            assert self.resident and self.late == self.xt == 4 and self.sf_slots == 2
            assert self.acc_slots == 1 and self.n == 256 and self.consumer_groups == 4
            assert self.delayed % 2 == self.steps % 2 == 0 and not self.split_edges
        if self.edge_down:
            assert self.split_fc1 and self.staged_tail and self.sf_slots == 2
            assert self.zt == 16 and self.fc2_steps == 2 and self.down_n == 256
            assert self.ts == 7 and self.hold_panels == 4 and not self.divide_down
            assert self.b1 == 2 * self.b2 and self.cluster == 2
            assert self.retire == (0,) * self.delayed + (2, 4, 8, 16)
            self.split_edges = True
        self._barriers()
        # Include the 16-byte alignment of metadata following the barriers.
        metadata_bytes = (self.meta_words + 2) * 4
        assert self.storage + ((len(self.counts) + 1) // 2) * 16 + metadata_bytes <= 227 * 1024

    @staticmethod
    def panel_width(dim: int, inter_dim: int) -> int:
        # Complete gate/up pairs determine FC1 width. FC2 independently
        # selects its output panel for the available Z storage.
        if inter_dim % 96 == 0:
            return 192
        # A full 96-pair panel and a 32-pair tail share the final X scan
        # when the upper accumulator can be borrowed for a long reduction.
        can_borrow = (dim + 127) // 128 * _SF_BYTES >= _A_BYTES and inter_dim >= _BORROW_PANELS * 96
        return 192 if can_borrow and inter_dim % 384 == 128 and dim % 64 == 0 else 256

    @staticmethod
    def down_panel_width(n: int, dim: int, inter_dim: int) -> int:
        z_strips = (inter_dim + _K_BYTES - 1) // _K_BYTES
        if z_strips > _MAX_N192_STRIPS:
            return _COMPACT_DOWN_N
        x_strips = (dim + _K_BYTES - 1) // _K_BYTES
        if z_strips <= _FULL_DOWN_STRIPS or x_strips < _MIN_BORROW_STRIPS:
            return n

        # On a long FC1 sweep, reclaim the fourth X slot when the Z
        # tail fills the N192 layout or the scales crowd out a stage.
        x_atoms = (x_strips + 1) // 2 * 2
        stage_bytes = n // 2 * _K_BYTES + 2 * _SF_BYTES
        reserved = _DEEP_X_CACHE * _A_BYTES + (z_strips + x_atoms) * _SF_BYTES
        if z_strips == _MAX_N192_STRIPS or reserved + _STREAM_STAGES * stage_bytes > _MAX_PAYLOAD:
            return _COMPACT_DOWN_N
        return n

    def _multicast_slots(self, fixed):
        # The last Z strips may replace X scales after the FC1 drain.
        # The shifted TMEM prefix already absorbs a partial strip.
        pool = _DEEP_X_CACHE - 1
        strips = self.zt - self.ts - int(self.ts_shift > 0)
        shared = max(strips - pool, 0)
        x_bytes = pool * _A_BYTES + max(shared * _A_BYTES, self.x_atoms * _SF_BYTES)
        stage_bytes = _MULTICAST_STAGES * (self.b_bytes + self.bs_bytes)
        if self.front_bytes or x_bytes + self.zt * _SF_BYTES + stage_bytes > _MAX_PAYLOAD:
            return fixed
        self.stages = _MULTICAST_STAGES
        self.zslots = self.ts + min(strips, pool)
        self.share_x_scales = shared > 0
        assert not shared or self.hold_panels * self.half >= shared * _K_BYTES
        return pool - (self.zslots - self.ts) + self.overlap

    def _try_x_tmem(self, fixed):
        # Retain a compact K32 or K64 tail in the interval ending at
        # column 416. Long hidden widths use these columns for Z.
        width = self.dim % 128
        if self.stages != 8 or self.ts_shift or self.suffix:
            return
        if self.x_transfers <= self.xt:
            return
        if width not in (32, 64):
            return
        self.x_tmem = width
        if width == 64:
            self.sf_slots = 1
        self.tx_col = self.z_col - width // 4
        assert self.sfb + self.sf_slots * 8 <= self.tx_col
        self.cache_len = self.xt - 1
        self.x_transfers = 1
        self._plan_slots(fixed)

    def _pack_z_prefix(self, fixed):
        # Align the SMEM part of Z to complete SW128 strips. One extra
        # 32-column group fits beside two SF slots, two groups need one
        # SF slot. An aligned K can also put two groups in a SW64 tile.
        deep = self.hold_panels == _DEEP_FIFO_PANELS
        shift = (self.inter_dim // 32) % 4 or 4
        if shift == 3:
            if not deep:
                return
            shift = 0
        assert fixed == self.overlap
        front = 64 * _M if shift == 4 else 0
        slots = self.zt - self.ts - int(shift > 0)
        stage = self.b_bytes + self.bs_bytes
        reserved = slots * _A_BYTES + front + (self.zt + self.x_atoms) * _SF_BYTES
        # Compacting a half strip can free two B stages. Recompute the
        # limit from the packed footprint before considering shared scales.
        limit = 7 if slots <= _MIN_X_CACHE else self.stages + 1
        stages = min(limit, (_MAX_PAYLOAD - reserved) // stage)
        shared = 0
        if deep:
            # The deferred Z tail can replace X scales when FC1 finishes.
            # Reserve the larger of the two regions, including padding.
            shared = slots - _DEEP_X_CACHE
            assert 1 <= shared <= 2
            saved = min(shared * _A_BYTES, self.x_atoms * _SF_BYTES)
            stages = min(7, (_MAX_PAYLOAD - reserved + saved) // stage)
        elif slots > _MIN_X_CACHE and (self.cluster == 4 or stages < _PAIR_CACHE_STAGES):
            # A CTA pair can hide weight loads with six stages. Two
            # pairs have a longer multicast and prefer an extra stage.
            saved = min(_A_BYTES, self.x_atoms * _SF_BYTES)
            available = min(7, (_MAX_PAYLOAD - reserved + saved) // stage)
            if available > max(stages, self.stages):
                shared = 1
                stages = available
        if stages <= self.stages:
            return
        self.stages = stages
        self.ts_shift = shift
        self.front_bytes = front
        self.z_col -= min(shift, 2) * 8
        self.sf_slots = 2 if shift < 2 else 1
        self.share_x_scales = shared > 0
        self.zslots = self.ts + slots - shared

    def _suffix_layout(self, fixed):
        # A full 128-column strip no longer fits. An independent tail
        # of 32, 64 or 96 bytes per row can spend the leftover storage.
        width = self.dim % 128
        if width not in (32, 64, 96) or not self.snake or self.x_transfers <= self.xt:
            return
        # A 96-byte fragment takes two TMA loads. If the complete
        # first pass already fits, this extra launch offsets the few
        # reloads saved near the end of the activation sequence.
        if width == 96 and self.pool == self.xt:
            return
        addr = (self.storage + 1023) // 1024 * 1024
        if addr + width * _M > _MAX_PAYLOAD:
            return
        self.suffix = width
        self.x_end = addr
        self.storage = addr + width * _M
        self.cache_len = self.xt - 1
        self.x_transfers = 1
        self._plan_slots(fixed)

    @cute.jit
    def _x_atom(self, matrix: cute.Tensor, k: cutlass.Constexpr):
        tile = (k, _M, 1)
        swizzle = 3 if cutlass.const_expr(k == _K_BYTES) else k // 32
        dest = cute.make_composed_layout(cute.make_swizzle(swizzle, 4, 3), 0, cute.make_layout(tile))
        atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), matrix, dest, tile
        )
        return atom

    def _plan_slots(self, fixed):
        # The live storage of X shrinks when a completed group of gate/up
        # blocks consumes its first Z strip. Alternate direction after each
        # panel. The retained suffix then becomes the next panel's prefix.
        xy = self.zslots - self.ts - self.overlap + fixed
        self.pool = min(self.cache_len, xy)
        self.x_offset = xy - self.pool
        self.expiring = self.pool - fixed
        cap = []
        for panel in range(self.x_panels):
            past = max(0, panel + min(panel, self.pairs) - self.hold_panels)
            groups = self.groups * (past + int(past < 2 * self.pairs and past % 4 == 2))
            occupied = (max(0, groups - self.ts_shift) + 3) // 4
            if self.borrow:
                tick = panel + min(panel, self.pairs)
                occupied = self.zslots - self.overlap if tick > self.smem_first else self.ts
                if self.defer_strip and self.smem_first < tick < self.full_pairs * 2:
                    # Keep one more X slot until the last pair has read it.
                    occupied -= 1
            free = max(0, self.zslots - self.overlap - occupied)
            cap.append(min(self.pool, fixed + free))
        cap.append(fixed)
        assert cap[0] == self.pool
        # Assign the slots that retire first to the lowest shared Z addresses.
        order = list(range(self.pool))
        expiry = []
        ids = []
        for p in range(self.x_panels):
            words = [order[k % cap[p]] for k in range(self.cache_len)]
            ids.append(words)
            nxt = words[::-1][: cap[p + 1]]
            expiry.extend(r for r in order if r not in nxt)
            order = nxt
        assert len(expiry) == self.expiring
        permanent = [r for r in range(self.pool) if r not in expiry]
        phys = expiry + permanent[-self.overlap :] + permanent[: -self.overlap]
        assert sorted(phys) == list(range(self.pool))
        # For each overlapping slot release the next X transfer after
        # the last physical FC2 strip using that slot. The final strip
        # has the existing z_free notification.
        steps = []
        retire = [0] * self.zt
        for r in range(self.expiring + self.overlap):
            end = (
                min(
                    self.inter_dim // 32,
                    4 * (self.x_offset + r + 1 + self.first_full_strip) + self.ts_shift,
                )
                - 1
            )
            steps.append(end // 4)
            if end // 4 < self.zt - 1:
                retire[end // 4] |= 1 << r
        self.refill = tuple(steps)
        self.retire = tuple(retire)
        positions = [[phys.index(r) for r in words] for words in ids]
        n = min(self.cache_len - self.pool, self.pool)

        def when(r):
            return r if r < self.expiring + self.overlap else r - self.pool

        positions[0][:n] = sorted(positions[0][:n], key=when)
        self.pool_cols = tuple(positions[0][: self.pool].index(r) for r in range(self.pool))
        assert self.pool <= 1 << _SLOT_BITS and self.x_panels <= 2 * (64 // _SLOT_BITS)
        # Pack one nibble per panel of each parity. The compact 32-bit
        # variant covers up to 16 panels and the wider form up to 32.
        self.at_even = tuple(
            sum(positions[p][k] << (_SLOT_BITS * (p // 2)) for p in range(0, self.x_panels, 2))
            for k in range(self.cache_len)
        )
        self.at_odd = tuple(
            sum(positions[p][k] << (_SLOT_BITS * (p // 2)) for p in range(1, self.x_panels, 2))
            for k in range(self.cache_len)
        )
        loads, releases, parity = ([0] * self.cache_len for _ in range(3))
        live = [None] * self.pool
        flip = 0
        for p in range(self.x_panels):
            for k in range(self.cache_len):
                j = self.cache_len - 1 - k if p & 1 else k
                r = positions[p][k]
                if p == 0 or k >= cap[p]:
                    assert live[r] is None
                    live[r] = j
                    loads[k] |= 1 << p
                    parity[k] |= ((flip >> r) & 1) << p
                    flip ^= 1 << r
                    self.x_transfers += 1
                assert live[r] == j
                if p + 1 == self.x_panels or k < self.cache_len - cap[p + 1]:
                    releases[k] |= 1 << p
                    live[r] = None
        assert all(x is None for x in live)
        self.loads = tuple(loads)
        self.releases = tuple(releases)
        self.parity = tuple(parity)
        self.flip = flip

        # Outside the retained prefix and suffix, every strip is loaded
        # and released once. The physical slots repeat after cap[p] uses,
        # with the opposite barrier phase on the next trip around the ring.
        self.slot_bits = (self.pool - 1).bit_length()
        if self.pair_fc1:
            assert self.slot_bits * self.x_panels <= 64
            self.x_map = tuple(
                sum(positions[p][k] << (p * self.slot_bits) for p in range(self.x_panels))
                for k in range(self.cache_len)
            )
        bits = self.slot_bits + 1
        assert bits * self.pool <= 64

        def pack_ring(p, start):
            word = 0
            for t in range(min(cap[p], self.cache_len - start)):
                u = start + t
                phase = (parity[u] >> p) & 1
                word |= (positions[p][u] | (phase << self.slot_bits)) << (bits * t)
            return word

        count = self.cache_len - 2 * self.pool
        compact = self.n == 256 or (self.down_tail and self.short_swap)
        threshold = _MIN_COMPACT_STREAM_STRIPS if compact else _MIN_STREAM_STRIPS
        self.stream_strips = count if count >= threshold else 0
        self.stream_words = ()
        if self.stream_strips:
            self.stream_words = tuple(
                (pack_ring(p, self.pool), bits * (cap[p] - 1)) for p in range(self.x_panels)
            )

        self.x_refills = tuple(
            (p & 1, start, self.cache_len - start, pack_ring(p, start))
            for p, start in enumerate(cap[:-1])
            if start < self.cache_len
        )

    def _barriers(self):
        # Every pair reuses these slots continuously across work items.
        arrivals = []

        def reserve(*counts):
            offset = len(arrivals)
            arrivals.extend(counts)
            return offset

        self.b_ready = reserve(*([2] * self.stages))
        self.b_free = reserve(*([self.cluster // 2] * self.stages))
        self.up_ready = self.b_ready
        self.up_free = self.b_free
        if self.separate_weights:
            self.up_ready = reserve(*([2] * self.up_stages))
            self.up_free = reserve(*([self.cluster // 2] * self.up_stages))
        self.x_ready = reserve(*([2] * self.pool))
        self.x_free = reserve(*([1] * self.pool))
        if self.x_tmem:
            self.tx_ready = reserve(8)
        self.p_ready = reserve(2)
        self.p_free = reserve(1)
        self.z_ready = reserve(*self.z_counts)
        if self.early_z:
            self.z_finish = reserve(self.pair_arrivals)
        if self.split_fc1:
            self.prefix_ready = reserve(1)
        self.z_free = reserve(1)
        self.late_slots = len(self.refill) if self.snake else 1 + self.overlap
        self.late_free = reserve(*([1] * self.late_slots))
        self.late_ready = reserve(*([2] * self.late))
        self.acc_ready = reserve(1, 1, 1, 1)
        if self.split_edges:
            self.low_ready = reserve(1)
        if self.divide_down:
            # Two of the three reader groups per CTA consume columns 0..127.
            self.low_free = reserve(2 * self.pair_arrivals // self.consumer_groups)
        if self.stagger_down or self.split_fc1:
            # Each half has two reader groups per CTA. A full-width
            # write must acquire both releases.
            self.acc_free = reserve(self.pair_arrivals // 2, self.pair_arrivals // 2)
        else:
            self.acc_free = reserve(
                *([self.pair_arrivals] * (self.acc_slots + int(self.borrow or self.short_swap)))
            )
        self.q_ready = reserve(*([1] * _META_SLOTS))
        # All epilogue lanes read the queue. Ranks 0 and 1 also have a
        # weight warp, and even ranks have one elected MMA issuer.
        self.queue_readers = (self.weight_warp + 1) * 32
        self.q_free = reserve(*([self.queue_readers] * _META_SLOTS))
        self.claim_ready = reserve(1)
        self.claim_free = reserve(self.cluster - 1)
        self.counts = tuple(arrivals)

        # Spread initialization over full warps. A mask selects the
        # barriers with each possible non-unit count in a 32-slot slab.
        blocks = [self.counts[i : i + 32] for i in range(0, len(arrivals), 32)]
        self.init_masks = tuple(
            tuple(
                (v, sum(1 << i for i, k in enumerate(block) if k == v)) for v in sorted(set(block)) if v != 1
            )
            for block in blocks
        )
        assert len(self.init_masks) < self.weight_warp
        self.meta_words = _META_SLOTS * 3
        self.threads = (self.work_warp + 1) * 32

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mXS: cute.Tensor,
        prob_or_rows,
        mB1: cute.Tensor,
        mS1: cute.Tensor,
        mB2: cute.Tensor,
        mS2: cute.Tensor,
        mEnd: cute.Tensor,
        mCounter: cute.Tensor,
        mOut: cute.Tensor,
        wide: Int32,
        sms: Int32,
        stream: cuda.CUstream,
    ):
        # An unweighted projection only needs the runtime capacity. The
        # original path takes it from the length of the probability tensor.
        # Both row coordinates have stride D. Right-align partial tiles in
        # a bounded window to let TMA zero-fill their unused rows. A short
        # input must bound the window itself, even for a single source row.
        # Only rows - window + 1 starting positions lie inside the allocation.
        rows = prob_or_rows if cutlass.const_expr(self.direct_down) else cute.size(prob_or_rows)
        window = cutlass.min(rows, _M)
        matrix = cute.make_tensor(
            cute.recast_ptr(mX.iterator, dtype=Uint8),
            cute.make_layout((self.dim, window, rows - window + 1), stride=(1, self.dim, self.dim)),
        )
        x_atom = self._x_atom(matrix, _K_BYTES)
        b1, s1 = self._weights(mB1, mS1, self.half if self.split_fc1 else self.n)
        b2, s2 = self._weights(mB2, mS2, self.down_n)
        xt0, xt1 = None, None
        if cutlass.const_expr(self.suffix > 0):
            xt0 = self._x_atom(matrix, min(64, self.suffix))
            if cutlass.const_expr(self.suffix == 96):
                xt1 = self._x_atom(matrix, 32)
        nt, ns = None, None
        if cutlass.const_expr(self.divide_down):
            # A pair of CTAs issues N128 from rows [0,128) and N64 from
            # [128,192). Both boxes share a single weight slot and credit.
            op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
            shape = (_K_BYTES, self.n, cute.size(mB2) // (self.n * 32))
            view = cute.make_tensor(cute.recast_ptr(mB2.iterator, dtype=Uint8), cute.make_layout(shape))
            lbox = (_K_BYTES, 64, 1)
            hbox = (_K_BYTES, 32, 1)
            ldest = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(lbox))
            hdest = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(hbox))
            nt, _ = cpasync.make_tiled_tma_atom(op, view, ldest, lbox)
            ns, _ = cpasync.make_tiled_tma_atom(op, view, hdest, hbox)
        elif cutlass.const_expr(self.edge_down):
            # Split FC2 into uniform N128 half-panels matching split-fc1 so every
            # MMA across FC1 and FC2 uses the same N128 shape on disjoint [0,128)
            # and [128,256) TMEM columns. Each ticket loads two consecutive K128
            # strips of one 128-row half and their two scale atoms.
            op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
            shape = (_K_BYTES, self.down_n, cute.size(mB2) // (self.down_n * 32))
            view = cute.make_tensor(cute.recast_ptr(mB2.iterator, dtype=Uint8), cute.make_layout(shape))
            box = (_K_BYTES, 64, 2)
            dest = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(box))
            nt, _ = cpasync.make_tiled_tma_atom(op, view, dest, box)
            sshape = (128, 8, cute.size(mS2) // 256)
            sbox = (128, 4, 2)
            sview = cute.make_tensor(cute.recast_ptr(mS2.iterator, dtype=Uint8), cute.make_layout(sshape))
            ns, _ = cpasync.make_tiled_tma_atom(op, sview, cute.make_layout(sbox), sbox)
        elif cutlass.const_expr(self.stagger_down):
            # Fetch 64 rows from each of two 128-row subpanels in one
            # transfer. Rank r gets rows 64*r and 128+64*r, 64 rows each.
            op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
            shape = (_K_BYTES, 128, cute.size(mB2) // (128 * 32))
            view = cute.make_tensor(cute.recast_ptr(mB2.iterator, dtype=Uint8), cute.make_layout(shape))
            box = (_K_BYTES, 64, 2)
            dest = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(box))
            nt, _ = cpasync.make_tiled_tma_atom(op, view, dest, box)
        elif cutlass.const_expr(self.down_tail):
            # Per CTA: 48 weight rows of two consecutive strips, and the first
            # 128-row scale fragment of both strips.
            op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
            shape = (_K_BYTES, self.n, cute.size(mB2) // (self.n * 32))
            view = cute.make_tensor(cute.recast_ptr(mB2.iterator, dtype=Uint8), cute.make_layout(shape))
            box = (_K_BYTES, 48, 2)
            dest = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(box))
            nt, _ = cpasync.make_tiled_tma_atom(op, view, dest, box)
            sshape = (128, 8, cute.size(mS2) // 256)
            sbox = (128, 4, 2)
            sview = cute.make_tensor(cute.recast_ptr(mS2.iterator, dtype=Uint8), cute.make_layout(sshape))
            ns, _ = cpasync.make_tiled_tma_atom(op, sview, cute.make_layout(sbox), sbox)
        # PDL lets the clusters initialize their pipelines while the queue resets.
        self.init_queue(mCounter).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)
        operands = (
            x_atom,
            mX if cutlass.const_expr(self.x_tmem) else None,
            mXS,
            prob_or_rows,
            b1,
            s1,
            b2,
            s2,
            nt,
            ns,
            mEnd,
            mCounter,
            mOut,
            xt0,
            xt1,
        )
        # The host launch picks a specialization. No device conditional
        # or per-row-count compilation is needed for this choice.
        if cutlass.const_expr(self.wide is not None):
            if wide != 0:
                self.wide._launch(operands, sms, stream)
            else:
                self._launch(operands, sms, stream)
        else:
            self._launch(operands, sms, stream)

    @cute.jit
    def _launch(self, operands, sms, stream):
        # The two cluster layouts can use different weight ring depths.
        self.kernel(Int32(self.stages - 1), *operands, self.cluster).launch(
            use_pdl=True,
            grid=(sms, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.cluster, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def init_queue(self, mCounter: cute.Tensor):
        cute.arch.griddepcontrol_launch_dependents()
        if cute.arch.thread_idx()[0] == 0:
            mCounter[0] = Int32(0)

    @cute.kernel
    def kernel(
        self,
        ring_mask: Int32,
        x_atom,
        tx,
        mXS: cute.Tensor,
        prob_or_rows,
        b1,
        s1,
        b2,
        s2,
        nt,
        ns,
        mEnd: cute.Tensor,
        mCounter: cute.Tensor,
        mOut: cute.Tensor,
        xt0,
        xt1,
        cluster: cutlass.Constexpr[int],
    ):
        rows = prob_or_rows if cutlass.const_expr(self.direct_down) else cute.size(prob_or_rows)
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(Uint8, cute.make_layout((self.storage,)), byte_alignment=1024)
        base = shared_address(buf.iterator)
        bar = smem.allocate_tensor(Int64, cute.make_layout((len(self.counts),)), byte_alignment=16).iterator
        meta = smem.allocate_tensor(Int32, cute.make_layout((self.meta_words + 2,)), byte_alignment=16)
        holder = shared_address(meta.iterator + self.meta_words + 1)
        mid = Int32(0)
        hi = Int32(0)
        if (warp == self.work_warp) | ((warp == self.weight_warp) & (rank < 2)):
            mid = mEnd[lane * 2]
            hi = mEnd[lane * 2 + 1]
        if warp == 0:
            cpasync.prefetch_descriptor(x_atom)
            if cutlass.const_expr(self.suffix > 0):
                cpasync.prefetch_descriptor(xt0)
                if cutlass.const_expr(self.suffix == 96):
                    cpasync.prefetch_descriptor(xt1)
            cpasync.prefetch_descriptor(b1)
            cpasync.prefetch_descriptor(s1)
            cpasync.prefetch_descriptor(b2)
            cpasync.prefetch_descriptor(s2)
            if cutlass.const_expr(self.down_tail or self.split_edges):
                cpasync.prefetch_descriptor(nt)
            if cutlass.const_expr(self.down_tail or self.divide_down or self.edge_down):
                cpasync.prefetch_descriptor(ns)
        for block in cutlass.range_constexpr(len(self.init_masks)):
            if warp == 1 + block:
                idx = lane + 32 * block
                count = Int32(1)
                for j in cutlass.range_constexpr(len(self.init_masks[block])):
                    num, bits = self.init_masks[block][j]
                    extra = Int32(num - 1)
                    if cutlass.const_expr(num == self.queue_readers):
                        extra += Int32((rank & 1) == 0)
                        if cutlass.const_expr(cluster == 4):
                            extra -= 32 * Int32(rank >= 2)
                    count += extra * Int32((Uint32(bits) >> lane) & Uint32(1))
                if idx < len(self.counts):
                    cute.arch.mbarrier_init(bar + idx, count)
                    cute.arch.mbarrier_init_fence()
        # The cluster rendezvous makes every initialized mbarrier
        # visible and establishes that both allocator warps are live.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == self.mma_warp:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder,
            )
        # Only the epilogue warps and the allocating MMA warp
        # access tensor memory. The two producer warps can start now.
        tbase = Int32(0)
        if (warp < self.weight_warp) | (warp == self.mma_warp):
            _asm(f"barrier.sync 7, {(self.weight_warp + 1) * 32};", "")
            tbase = Int32(ld_shared_u32(holder))
        if warp == self.work_warp:
            d0, d1 = None, None
            if cutlass.const_expr(self.suffix > 0):
                d0 = _descriptor(xt0)
                if cutlass.const_expr(self.suffix == 96):
                    d1 = _descriptor(xt1)
            self._schedule(
                _descriptor(x_atom),
                mXS,
                mEnd,
                mid,
                hi,
                mCounter,
                rows,
                base,
                bar,
                meta,
                rank,
                lane,
                d0,
                d1,
            )
        elif warp == self.weight_warp:
            if rank < 2:
                td, tsd = None, None
                if cutlass.const_expr(self.down_tail or self.split_edges):
                    td = _descriptor(nt)
                if cutlass.const_expr(self.down_tail or self.divide_down or self.edge_down):
                    tsd = _descriptor(ns)
                first_b = self._initial_weight(mEnd, mid, hi, lane, rows, bar)
                self._load_weights(
                    first_b,
                    _descriptor(b1),
                    _descriptor(s1),
                    _descriptor(b2),
                    _descriptor(s2),
                    td,
                    tsd,
                    base,
                    bar,
                    meta,
                    rank,
                )
        elif warp == self.mma_warp:
            if (rank & 1) == 0:
                with cute.arch.elect_one():
                    self._compute(ring_mask, base, tbase, bar, meta, Int32(3) << rank)
        else:
            prob = None if cutlass.const_expr(self.direct_down) else prob_or_rows
            self._epilogue(tx, prob, mOut, base, tbase, bar, meta, warp, lane, rank & ~1, rows)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == self.mma_warp:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)

    @cute.jit
    def _weights(self, mB: cute.Tensor, mS: cute.Tensor, width: cutlass.Constexpr):
        # Each sender fetches half a panel for one or both CTA pairs.
        weight_shape = (_K_BYTES, width, cute.size(mB) // (width * 32))
        target = (_K_BYTES, width // 2, 2 if width == _COMPACT_DOWN_N else 1)
        view = cute.make_tensor(cute.recast_ptr(mB.iterator, dtype=Uint8), cute.make_layout(weight_shape))
        dest = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(target))
        op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
        b, _ = cpasync.make_tiled_tma_atom(op, view, dest, target)
        # A 256-word tile can collapse to one TMA mode. Use bytes to
        # preserve both coordinates for the smallest scale transfer.
        sf_view = cute.make_tensor(
            cute.recast_ptr(mS.iterator, dtype=Uint8),
            cute.make_layout((128, cute.size(mS) // 32)),
        )
        sf_tile = (128, 8)
        sf, _ = cpasync.make_tiled_tma_atom(op, sf_view, cute.make_layout(sf_tile), sf_tile)
        return b, sf

    @cute.jit
    def _claim(self, counter, bar, meta, rank, lane, epoch, count):
        ticket = Int32(0)
        if lane == 0:
            if rank == 0:
                _cluster_acquire(bar + self.claim_free, (epoch & 1) ^ 1)
                cute.arch.griddepcontrol_wait()
                ticket = _take(counter.iterator.toint(), count)
                for peer in cutlass.range_constexpr(1, self.cluster):
                    addr = _bar_address(meta.iterator + self.meta_words, Int32(peer))
                    ack = _bar_address(bar + self.claim_ready, Int32(peer))
                    _asm(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [$0], $1, [$2];",
                        "r,r,r",
                        addr,
                        ticket,
                        ack,
                    )
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(bar + self.claim_ready, 4)
                _cluster_acquire(bar + self.claim_ready, epoch & 1)
                ticket = meta[self.meta_words]
                arrive_cluster_barrier(bar + self.claim_free, Int32(0))
        return cute.arch.shuffle_sync(ticket, offset=0)

    @cute.jit
    def _prefix_tiles(self, mid, hi, lane, first_row):
        # Each lane covers two consecutive experts, including empty runs.
        lo = cute.arch.shuffle_sync(hi, offset=(lane + 31) & 31) * Int32(lane != 0)
        lo += first_row * Int32(lane == 0)
        shift = self.tile_shift
        even_n = ((mid - lo - 1) >> shift) + 1
        odd_n = ((hi - mid - 1) >> shift) + 1
        end_b = even_n + odd_n
        for j in cutlass.range_constexpr(5):
            hop = 1 << j
            prev = cute.arch.shuffle_sync_up(end_b, offset=hop, mask_and_clamp=0)
            end_b += prev * Int32(lane >= hop)
        return lo, even_n, end_b - odd_n, end_b

    @cute.jit
    def _advance(self, mEnd, tile, lane, segment, mid, hi, lo, even_n, end_a, end_b, total):
        # Per-cluster tickets increase monotonically. A warp scans each
        # segment at most once, carrying both the row and tile prefixes.
        while (tile >= total) & (segment + _EXPERTS_PER_WARP < cute.size(mEnd)):
            first_row = cute.arch.shuffle_sync(hi, offset=31)
            segment += _EXPERTS_PER_WARP
            mid = mEnd[segment + lane * 2]
            hi = mEnd[segment + lane * 2 + 1]
            lo, even_n, end_a, end_b = self._prefix_tiles(mid, hi, lane, first_row)
            end_a += total
            end_b += total
            total = cute.arch.shuffle_sync(end_b, offset=31)
        return segment, mid, hi, lo, even_n, end_a, end_b, total

    @cute.jit
    def _chunk(self, rows):
        chunk = Int32(1)
        if cutlass.const_expr(self.resident and self.cluster == 2 and not self.queue_grain):
            waves = 1 + (rows - 1) // (_M * cute.arch.grid_dim()[0])
            chunk += Int32((waves % 2 == 0) & (waves >= _MIN_PAIRED_WAVES))
        return chunk

    @cute.jit
    def _initial_weight(self, mEnd, mid, hi, lane, rows, bar):
        # Obtain the opening expert directly without waiting for the scheduler.
        lo, even_n, end_a, end_b = self._prefix_tiles(mid, hi, lane, Int32(0))
        tile = cute.arch.block_idx()[0] // self.cluster
        tile *= self._chunk(rows)
        segment = Int32(0)
        if cutlass.const_expr(self.segmented):
            total = cute.arch.shuffle_sync(end_b, offset=31)
            segment, mid, hi, lo, even_n, end_a, end_b, total = self._advance(
                mEnd, tile, lane, segment, mid, hi, lo, even_n, end_a, end_b, total
            )
        ea = cute.arch.popc(cute.arch.vote_ballot_sync(tile >= end_a))
        eb = cute.arch.popc(cute.arch.vote_ballot_sync(tile >= end_b))
        expert = ea + eb
        # Slot zero needs no read by this warp. Still return its credit.
        cute.arch.mbarrier_arrive(bar + self.q_free)
        return segment + expert - Int32(expert == _EXPERTS_PER_WARP) * (segment + _EXPERTS_PER_WARP + 1)

    @cute.jit
    def _schedule(self, desc, mXS, mEnd, mid, hi, mCounter, rows, base, bar, meta, rank, lane, d0, d1):
        width = _M * self.cluster
        segment = Int32(0)
        lo, even_n, end_a, end_b = self._prefix_tiles(mid, hi, lane, Int32(0))
        total = cute.arch.shuffle_sync(end_b, offset=31)
        chunk = self._chunk(rows)
        if cutlass.const_expr(self.queue_grain):
            # The live rows give a lower bound on the tile count. Padding
            # individual experts can only lengthen the single-ticket tail.
            groups = cute.size(mEnd)
            tiles = mEnd[groups - 1] >> self.tile_shift
            clusters = cute.arch.grid_dim()[0] // self.cluster
            bulk = cutlass.max(Int32(0), tiles - (1 + _SINGLE_TAIL_WAVES) * clusters)
            # A sparse wave of pairs spans many distinct weight sets.
            pairs = (bulk >> 1) * Int32(tiles >= groups * _PAIR_TILES_PER_EXPERT)
        window = cutlass.min(rows, _M)
        seq = Int32(0)
        epoch = Int32(0)
        done = Int32(0)
        while done == 0:
            start = (cute.arch.block_idx()[0] // self.cluster) * chunk
            count = chunk
            if epoch != 0:
                prefix = (cute.arch.grid_dim()[0] // self.cluster) * chunk
                ticket = self._claim(mCounter, bar, meta, rank, lane, epoch - 1, chunk)
                start = prefix + ticket
                if cutlass.const_expr(self.queue_grain):
                    # Ticket q starts after q single tiles plus one extra
                    # tile for every earlier paired ticket.
                    start += cutlass.min(ticket, pairs)
                    count = chunk + Int32(ticket < pairs)
            for k in cutlass.range(count, unroll=1):
                tile = start + k
                if cutlass.const_expr(self.segmented):
                    segment, mid, hi, lo, even_n, end_a, end_b, total = self._advance(
                        mEnd, tile, lane, segment, mid, hi, lo, even_n, end_a, end_b, total
                    )
                if tile < total:
                    ea = cute.arch.popc(cute.arch.vote_ballot_sync(tile >= end_a))
                    eb = cute.arch.popc(cute.arch.vote_ballot_sync(tile >= end_b))
                    expert = segment + ea + eb
                    odd = ea - eb
                    first = cute.arch.shuffle_sync(lo + (mid - lo) * odd, offset=eb)
                    last = cute.arch.shuffle_sync(mid + (hi - mid) * odd, offset=eb)
                    previous = cute.arch.shuffle_sync(end_a - even_n * (1 - odd), offset=eb)
                    origin = first + (tile - previous) * width
                    begin = origin + cutlass.min(rank * _M, last - origin)
                    valid = cutlass.min(Int32(_M), last - begin)
                    self._publish(bar, meta, seq, expert, begin, valid)
                    # Keep the window origin nonnegative even if the first
                    # expert ends within the first M rows of the input.
                    offset = cutlass.min(begin, window - valid)
                    if cutlass.const_expr(self.snake):
                        self._load_cache(
                            desc,
                            mXS,
                            base,
                            bar,
                            lane,
                            begin,
                            valid,
                            offset,
                            seq,
                            (seq & 1) * self.flip,
                            d0,
                            d1,
                        )
                    else:
                        self._load_x(desc, mXS, base, bar, lane, begin, valid, offset, seq)
                    seq += 1
                else:
                    done = Int32(1)
            epoch += 1
        if seq > 0:
            _cluster_acquire(bar + self.p_free, (seq - 1) & 1)
        # Never finish before the init grid, even without a dynamic claim.
        cute.arch.griddepcontrol_wait()
        self._publish(bar, meta, seq, Int32(-1), Int32(0), Int32(0))

    @cute.jit
    def _pack_x_scales(self, mXS, base, first, valid, lane):
        # A lane owns four rows of the scale matrix. Read adjacent
        # columns together, then store one vector per 128-row scale atom.
        # Bound the live vectors when a wide X needs many scale atoms.
        width = 4 if self.x_atoms % 4 == 0 else 2
        for word in cutlass.range(0, self.x_atoms, width, unroll=2):
            vals = []
            for i in cutlass.range_constexpr(4):
                row = lane + i * 32
                src = first + cutlass.min(row, valid - 1)
                src = cutlass.max(src, Int32(0))
                vals.append(
                    _load_words(
                        mXS.iterator.toint() + (Int64(src) * self.x_atoms + word) * 4,
                        width,
                    )
                )
            start = base + self.xs_base + word * _SF_BYTES
            if cutlass.const_expr(self.xs_tail > 0):  # noqa: SIM102 - Static and runtime guards.
                if word >= self.x_atoms - self.xs_tail:
                    start = base + self.zs_base + (word - (self.x_atoms - self.xs_tail)) * _SF_BYTES
            for i in cutlass.range_constexpr(width):
                st_shared_v4_u32(
                    start + i * _SF_BYTES + lane * 16,
                    vals[0][i],
                    vals[1][i],
                    vals[2][i],
                    vals[3][i],
                )
        _release_smem()
        cute.arch.sync_warp()

    @cute.jit
    def _load_x(self, desc, mXS, base, bar, lane, first, valid, offset, seq):
        origin = first - offset
        leader = cute.arch.block_idx_in_cluster() & ~1
        _cluster_acquire(bar + self.p_free, (seq & 1) ^ 1)
        with cute.arch.elect_one():
            ready = _bar_address(bar + self.p_ready, leader)
            for j in cutlass.range_constexpr(self.late, self.xt):
                pinned_ptr = base + self.x_base + j * _A_BYTES
                first_k = j - self.late
                _transfer(
                    pinned_ptr,
                    desc,
                    (first_k * _K_BYTES, offset, origin),
                    ready,
                    None,
                    _EVICT_FIRST,
                )
        self._pack_x_scales(mXS, base, first, valid, lane)
        with cute.arch.elect_one():
            if cutlass.const_expr(self.early_pins):
                _asm(
                    "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                    "r,r",
                    _bar_address(bar + self.p_ready, leader),
                    Int32(self.early_pins * _A_BYTES),
                )
            else:
                _notify(bar + self.p_ready, leader)
        with cute.arch.elect_one():
            for r in cutlass.range_constexpr(self.late):
                _wait(bar + self.late_free + 1 + r, (seq & 1) ^ 1)
                late_ack = _bar_address(bar + self.late_ready + r, leader)
                _transfer(
                    base + self.x_base + r * _A_BYTES,
                    desc,
                    ((self.early_pins + r) * _K_BYTES, offset, origin),
                    late_ack,
                    None,
                    _EVICT_FIRST,
                )
                _asm(
                    "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                    "r,r",
                    late_ack,
                    Int32(_A_BYTES),
                )

    @cute.jit
    def _next_x(self, word, shift, epoch):
        # Apply the work item's phase only to the returned slot. The
        # packed ring tracks phase changes within the current panel.
        bits = self.slot_bits + 1
        head = Int32(word) & ((1 << bits) - 1)
        slot = head & ((1 << self.slot_bits) - 1)
        phase = (head >> self.slot_bits) ^ ((epoch >> slot) & 1)
        tail = Uint64(head ^ (1 << self.slot_bits)) << shift
        return slot, phase, (word >> bits) | tail

    @cute.jit
    def _to_slot(self, desc, bar, base, offset, origin, slot, col, phase, policy):
        _wait(bar + self.x_free + slot, phase ^ 1)
        ack = _bar_address(bar + self.x_ready + slot, (cute.arch.block_idx_in_cluster() & ~1))
        _transfer(
            base + self.front_bytes + (self.x_offset + slot) * _A_BYTES,
            desc,
            (col * _K_BYTES, offset, origin),
            ack,
            None,
            policy,
        )
        _asm(
            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
            "r,r",
            ack,
            Int32(_A_BYTES),
        )

    @cute.jit
    def _load_cache(self, desc, mXS, base, bar, lane, first, valid, offset, seq, epoch, d0, d1):
        origin = first - offset
        _cluster_acquire(bar + self.p_free, (seq & 1) ^ 1)
        # Load the slots beyond the Z region as soon as FC1 is done.
        with cute.arch.elect_one():
            if cutlass.const_expr(self.suffix != 0):
                ack = _bar_address(bar + self.p_ready, (cute.arch.block_idx_in_cluster() & ~1))
                _transfer(
                    base + self.x_end,
                    d0,
                    (self.cache_len * 128, offset, origin),
                    ack,
                    None,
                    _EVICT_FIRST,
                )
                if cutlass.const_expr(self.suffix == 96):
                    _transfer(
                        base + self.x_end + 64 * _M,
                        d1,
                        (self.cache_len * 128 + 64, offset, origin),
                        ack,
                        None,
                        _EVICT_FIRST,
                    )
            for r in cutlass.range_constexpr(self.expiring + self.overlap, self.pool):
                self._to_slot(
                    desc,
                    bar,
                    base,
                    offset,
                    origin,
                    Int32(r),
                    Int32(self.pool_cols[r]),
                    (epoch >> r) & 1,
                    self.first_hint,
                )
        self._pack_x_scales(mXS, base, first, valid, lane)
        with cute.arch.elect_one():
            if cutlass.const_expr(self.suffix != 0):
                _asm(
                    "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                    "r,r",
                    _bar_address(bar + self.p_ready, (cute.arch.block_idx_in_cluster() & ~1)),
                    Int32(self.suffix * _M),
                )
            else:
                _notify(bar + self.p_ready, (cute.arch.block_idx_in_cluster() & ~1))
            for r in cutlass.range_constexpr(self.late_slots):
                if cutlass.const_expr(self.refill[r] == self.zt - 1):
                    _wait(bar + self.z_free, (seq & 1) ^ 1)
                else:
                    _wait(bar + self.late_free + r, (seq & 1) ^ 1)
                self._to_slot(
                    desc,
                    bar,
                    base,
                    offset,
                    origin,
                    Int32(r),
                    Int32(self.pool_cols[r]),
                    (epoch >> r) & 1,
                    self.first_hint,
                )
            # The first full bank is in flight. Issue every subsequent miss
            # in consumption order, waiting on precisely the overwritten slot.
            for group in cutlass.range_constexpr(len(self.x_refills)):
                backward, start, count, slots = self.x_refills[group]
                word = Uint64(slots)
                shift = (start - 1) * (self.slot_bits + 1)
                for i in cutlass.range(count, unroll=1):
                    slot, ph, word = self._next_x(word, shift, epoch)
                    index = self.cache_len - 1 - start - i if backward else start + i
                    # Long sweeps compete with weight tiles for L2 capacity.
                    if cutlass.const_expr(not self.long_reduction or self.cache_len <= self.reuse_strips):
                        policy = Int64(_EVICT_LAST)
                    elif cutlass.const_expr(group + 1 == len(self.x_refills)):
                        # FC2 and the next work item do not reuse this X.
                        policy = Int64(_EVICT_FIRST)
                    else:
                        # The reverse sweep consumes its first strips from SMEM.
                        # Favor just the next reloaded interval in traversal order.
                        edge = self.cache_len - self.x_refills[group + 1][1]
                        position = start + i
                        keep = (position >= edge - self.reuse_strips) & (position < edge)
                        policy = Int64(_EVICT_FIRST) + Int64(keep) * Int64(_EVICT_LAST - _EVICT_FIRST)
                    self._to_slot(desc, bar, base, offset, origin, slot, index, ph, policy)
                    if cutlass.const_expr(
                        self.n == 192
                        and self.cache_len >= _MIN_PAIRED_STRIPS
                        and group >= self.pairs
                        and start < _DEEP_X_CACHE
                    ):
                        # Single-panel sweeps lose lookahead as X yields space to Z.
                        # Prefetch within this sweep, skipping its near-turn region.
                        lead = _DEEP_X_CACHE - start
                        ahead = i + lead
                        future = index - lead if backward else index + lead
                        need = (ahead >= count // 3) & (ahead < count) & (valid > 0)
                        _asm(
                            "{ .reg .pred issue; setp.ne.b32 issue, $4, 0; "
                            "@issue cp.async.bulk.prefetch.tensor.3d.L2.global [$0, {$1, $2, $3}]; }",
                            "l,r,r,r,r",
                            desc,
                            future * _K_BYTES,
                            offset,
                            origin,
                            Int32(need),
                        )

    @cute.jit
    def _weight_offsets(self, seq):
        # Different stage sizes require independent ticket sequences.
        if cutlass.const_expr(self.separate_weights):
            return seq * self.b1, seq * self.full_down
        start = seq * self.strips
        return start, start + self.b1

    @cute.jit
    def _load_weights(self, initial, b1, s1, b2, s2, td, tsd, base, bar, meta, rank):
        seq = Int32(0)
        expert = initial
        while expert >= 0:
            up_pos, down_pos = self._weight_offsets(seq)
            if cutlass.const_expr(self.separate_weights):  # noqa: SIM102 - Static and runtime guards.
                # All pairs return credits to both senders. At a phase
                # change, wait for the last outstanding read of the
                # previous ring before writing a different panel width.
                if seq > 0:
                    prev = down_pos - 1
                    _wait(bar + self.b_free + prev % self.stages, (prev // self.stages) & 1)
            self._fetch(
                b1,
                s1,
                base,
                bar,
                rank,
                up_pos,
                expert * self.b1,
                self.b1,
                False,
                edge_b=td if cutlass.const_expr(self.edge_down) else None,
            )
            if cutlass.const_expr(self.separate_weights):
                last = up_pos + self.b1 - 1
                _wait(bar + self.up_free + last % self.up_stages, (last // self.up_stages) & 1)
            first = expert * self.b2
            self._fetch(b2, s2, base, bar, rank, down_pos, first, self.full_down, True, edge_b=td, high_b=tsd)
            if cutlass.const_expr(self.down_tail):
                self._fetch(
                    td,
                    tsd,
                    base,
                    bar,
                    rank,
                    down_pos + self.full_down,
                    first + self.full_down,
                    self.narrow_steps,
                    True,
                    True,
                )
            seq += 1
            expert, _, _ = self._read_item(bar, meta, seq)

    @cute.jit
    def _fetch(
        self,
        b,
        s,
        base,
        bar,
        rank,
        pos,
        begin,
        count: cutlass.Constexpr,
        down: cutlass.Constexpr,
        narrow: cutlass.Constexpr = False,
        edge_b=None,
        high_b=None,
    ):
        # Multicast the low and high half panels to the even and odd
        # CTAs respectively. Both MMA leaders return each sender's credit.
        targets = None if cutlass.const_expr(self.cluster == 2) else Int32(0b0101) << rank
        stride_b = self.down_bytes if down else self.b_bytes
        stride_s = self.bs_bytes
        rows = 48 if cutlass.const_expr(narrow) else (self.down_n if down else self.n) // 2
        stages = self.stages if down else self.up_stages
        ready_base = self.b_ready if down else self.up_ready
        free_base = self.b_free if down else self.up_free
        b_addr = self.b_base if down else self.up_base
        policy = self.weight_hint if cutlass.const_expr(down) else self.fc1_hint
        with cute.arch.elect_one():
            for i in cutlass.range(count, unroll=1):
                ticket = pos + i
                if cutlass.const_expr(stages >= 8):
                    lap = Int32(Uint32(ticket) // Uint32(stages))
                    slot = ticket - lap * stages
                    phase = lap & 1
                else:
                    slot = ticket % stages
                    phase = (ticket // stages) & 1
                _wait(bar + free_base + slot, phase ^ 1)
                ready = _bar_address(bar + ready_base + slot, Int32(0))
                # Narrow transfers fetch two strips. For odd K strip counts
                # the second half may cross the expert boundary. The MMA
                # loop ignores that half and retires the slot exactly once.
                idx = begin + i * (2 if cutlass.const_expr(narrow) else 1)
                if cutlass.const_expr(not down and self.pair_fc1):
                    # Emit weights in panel order 0,2,1,3. Original even
                    # panels use forward K and odd panels use reverse K.
                    pair = Int32(Uint32(i) // Uint32(2 * self.xt))
                    k = (i >> 1) - pair * self.xt
                    rev = pair & 1
                    src = pair * 2 - rev + 2 * (i & 1)
                    if cutlass.const_expr(self.close_pair):
                        src -= Int32(pair == self.pairs - 1) * (i & 1)
                    idx = begin + src * self.xt + k + rev * (self.xt - 1 - 2 * k)
                    if cutlass.const_expr(self.fc1_steps != 2 * self.pairs):  # noqa: SIM102 - Keep static and runtime predicates separate.
                        if i >= self.pairs * self.xt * 2:
                            if cutlass.const_expr(self.pairs % 2):
                                # Two even panels share the forward scan; the odd one is last.
                                idx = begin + (2 * (self.fc1_steps - 1) * self.xt - 1) - i
                            else:
                                idx = begin + i + ((i // self.xt) & 1) * (self.xt - 1 - (i % self.xt) * 2)
                elif cutlass.const_expr(down and self.down128):
                    # An odd final strip reuses the preceding strip as
                    # padding. Keep both demand loads inside this panel.
                    idx = begin + 2 * i - ((i + 1) // self.narrow_steps) * (self.zt % 2)
                elif cutlass.const_expr(not down and self.snake):
                    idx += ((i // self.xt) & 1) * (self.xt - 1 - (i % self.xt) * 2)
                dst = base + b_addr + slot * stride_b
                if rank == 0:
                    sf = base + self.bs_base + slot * stride_s
                    if cutlass.const_expr(down and self.edge_down):
                        hi = i >> 3
                        f_panel = hi >> 1
                        f_half = hi & 1
                        f_pair = i & 7
                        f_k = begin + f_panel * 16 + f_pair * 2
                        _transfer(sf, high_b, (0, f_half * 4, f_k), ready, Int32(self.panel_mask), policy)
                    else:
                        sf_rows = 4 if down and self.down128 else 8
                        coord = (0, 0, idx) if cutlass.const_expr(narrow) else (0, idx * sf_rows)
                        _transfer(sf, s, coord, ready, Int32(self.panel_mask), policy)
                row = rank * rows
                if cutlass.const_expr(down and self.inline_tail):
                    # Each CTA consumes the leading 48 rows of its regular
                    # TMA box for the final N96 operation.
                    row = rank * (rows - (rows // 2) * Int32(i >= self.b2 - self.zt))
                if cutlass.const_expr(not down and self.split_fc1):
                    # A single box supplies two successive strips of this
                    # half. Rank r loads its own 64 rows of each strip.
                    _transfer(dst, b, (0, rank * rows // 2, idx * 2), ready, targets, policy)
                elif cutlass.const_expr(down and self.edge_down):
                    hi = i >> 3
                    f_panel = hi >> 1
                    f_half = hi & 1
                    f_pair = i & 7
                    f_k = begin + f_panel * 16 + f_pair * 2
                    _transfer(dst, edge_b, (0, f_half * 128 + rank * 64, f_k), ready, targets, policy)
                elif cutlass.const_expr(down and self.split_edges):
                    strip = i % self.zt
                    edge = (strip == 0) | (strip == self.zt - 1)
                    if cutlass.const_expr(self.inline_tail):
                        edge = edge & (i < self.b2 - self.zt)
                    if edge:
                        if cutlass.const_expr(self.divide_down):
                            _transfer(dst, edge_b, (0, rank * 64, idx), ready, targets, policy)
                            _transfer(
                                dst + 64 * _K_BYTES, high_b, (0, 128 + rank * 32, idx), ready, targets, policy
                            )
                        else:
                            _transfer(dst, edge_b, (0, rank * 64, idx * 2), ready, targets, policy)
                    else:
                        _transfer(dst, b, (0, row, idx), ready, targets, policy)
                else:
                    _transfer(dst, b, (0, row, idx), ready, targets, policy)
                if cutlass.const_expr(not down and self.edge_down):
                    # Prefetch upcoming FC1 weights and, on the last FC1 tickets,
                    # the opening P0-low FC2 tickets within the same expert.
                    cluster = cute.arch.block_idx()[0] // self.cluster
                    sender = cluster % _OAI_PREFETCH_CLUSTERS == 0
                    future = idx + _OAI_FC1_PREFETCH_DISTANCE
                    _asm(
                        "{ .reg .pred issue; setp.ne.b32 issue, $4, 0; "
                        "@issue cp.async.bulk.prefetch.tensor.3d.L2.global [$0, {$1, $2, $3}]; }",
                        "l,r,r,r,r",
                        b,
                        Int32(0),
                        rank * rows // 2,
                        future * 2,
                        Int32(sender & (future < begin + count)),
                    )
                    fc2_pair = i - (count - _OAI_FC1_TO_FC2_PREFETCH)
                    fc2_k = (begin >> 1) + fc2_pair * 2
                    _asm(
                        "{ .reg .pred issue; setp.ne.b32 issue, $4, 0; "
                        "@issue cp.async.bulk.prefetch.tensor.3d.L2.global [$0, {$1, $2, $3}]; }",
                        "l,r,r,r,r",
                        edge_b,
                        Int32(0),
                        rank * 64,
                        fc2_k,
                        Int32(sender & (i >= count - _OAI_FC1_TO_FC2_PREFETCH)),
                    )
                elif cutlass.const_expr(down and not narrow and self.edge_down):
                    cluster = cute.arch.block_idx()[0] // self.cluster
                    sender = cluster % _OAI_PREFETCH_CLUSTERS == 0
                    fut_i = i + _OAI_FC2_PREFETCH_DISTANCE
                    fut_hi = fut_i >> 3
                    fut_panel = fut_hi >> 1
                    fut_half = fut_hi & 1
                    fut_pair = fut_i & 7
                    fut_k = begin + fut_panel * 16 + fut_pair * 2
                    _asm(
                        "{ .reg .pred issue; setp.ne.b32 issue, $4, 0; "
                        "@issue cp.async.bulk.prefetch.tensor.3d.L2.global [$0, {$1, $2, $3}]; }",
                        "l,r,r,r,r",
                        edge_b,
                        Int32(0),
                        fut_half * 128 + rank * 64,
                        fut_k,
                        Int32(sender & (fut_i < count)),
                    )
                elif cutlass.const_expr(down and not narrow and self.prefetch_down):
                    # One cluster per group prefetches both halves. Hints
                    # never cross the expert or replace a demand load.
                    cluster = cute.arch.block_idx()[0] // self.cluster
                    sender = cluster % _DOWN_PREFETCH_CLUSTERS == 0
                    distance = _PAIRED_DOWN_PREFETCH_DISTANCE if self.front_split else _DOWN_PREFETCH_DISTANCE
                    future = idx + distance
                    limit = self.b2 - 1 if self.down128 else count
                    _asm(
                        "{ .reg .pred issue; setp.ne.b32 issue, $4, 0; "
                        "@issue cp.async.bulk.prefetch.tensor.3d.L2.global [$0, {$1, $2, $3}]; }",
                        "l,r,r,r,r",
                        b,
                        Int32(0),
                        rank * rows,
                        future,
                        Int32(sender & (future < begin + limit)),
                    )
                expected = stride_b + Int32(rank == 0) * (2 * stride_s)
                for peer in cutlass.range_constexpr(0, self.cluster, 2):
                    _asm(
                        "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                        "r,r",
                        _bar_address(bar + ready_base + slot, Int32(peer)),
                        expected,
                    )

    @cute.jit
    def _compute(self, ring_mask, base, tbase, bar, meta, mask):
        seq = Int32(0)
        expert, _, _ = self._read_item(bar, meta, seq)
        while expert >= 0:
            _wait(bar + self.p_ready, seq & 1)
            _acquire_smem()
            tcgen05_fence_after()
            if cutlass.const_expr(self.xs_tail > 0):
                for tail in cutlass.range_constexpr(self.xs_tail):
                    _copy_sf(
                        tbase + self.z_col - (self.xs_tail - tail) * 4, base + self.zs_base + tail * _SF_BYTES
                    )
            if cutlass.const_expr(self.pin_xs):
                for tail in cutlass.range_constexpr(self.xt - (self.x_atoms - 2)):
                    _copy_sf(
                        tbase + self.z_col - 8 + tail * 4,
                        base + self.xs_base + (self.x_atoms - 2 + tail) * _SF_BYTES,
                    )
            up_pos, down_pos = self._weight_offsets(seq)
            step = seq * self.steps
            self._product(ring_mask, base, tbase, bar, mask, up_pos, step, seq, True)
            if cutlass.const_expr(not self.share_x_scales):
                _done(bar + self.p_free, mask)
            self._product(
                ring_mask,
                base,
                tbase,
                bar,
                mask,
                down_pos,
                step + self.fc1_steps,
                seq,
                False,
            )
            if cutlass.const_expr(self.share_x_scales):
                # Do not repack the next X scales until FC2 has consumed Z.
                _done(bar + self.p_free, mask)
            _done(bar + self.z_free, mask)
            seq += 1
            expert, _, _ = self._read_item(bar, meta, seq)

    def _mm_count(self, strip, first):
        end = self.dim if first else self.inter_dim
        return min(4, (end - strip * 128) // 32)

    @cute.jit
    def _stage_packet(self, ring_mask, base, tbase, bar, pos_b, first: cutlass.Constexpr):
        stages = self.up_stages if first else self.stages
        ready_base = self.up_ready if first else self.b_ready
        # Stage the two weight scale atoms before waiting on
        # X or Z, so these copies can begin independently.
        lap_b = Int32(Uint32(pos_b) // Uint32(stages))
        if cutlass.const_expr(stages == 8):
            # Use a runtime mask to keep slot descriptors local to the
            # inner loop, without an address dependency on the wait.
            slot = pos_b & ring_mask
        else:
            slot = pos_b - lap_b * stages
        _wait(bar + ready_base + slot, lap_b & 1)
        # The same elected thread owns all TMEM scale writes
        # and uses. Fence on both sides of the B stage handoff,
        # before overwriting a previous scale packet.
        tcgen05_fence_after()
        if cutlass.const_expr(stages == 8):
            sslot = slot & (self.sf_slots - 1)
        else:
            sslot = pos_b & (self.sf_slots - 1)
        sa = tbase + self.sfa + 4 * sslot
        sb = tbase + self.sfb + 8 * sslot
        bs = base + self.bs_base + slot * self.bs_bytes
        _copy_sf(sb, bs)
        _copy_sf(sb + 4, bs + _SF_BYTES)
        return slot, sa, sb

    @cute.jit
    def _shifted_mma(
        self,
        tbase,
        acc,
        a,
        bd,
        sa,
        sb,
        k: cutlass.Constexpr,
        byte: cutlass.Constexpr,
        width,
    ):
        logical = k * 4 + byte
        if cutlass.const_expr(logical < (_TMEM_COLUMNS - self.z_col) // 8):
            at = tbase + self.z_col + logical * 8
            _tcgen05_gemm(acc, at, bd, sa, sb, k * 4 + byte, byte, True, width)
        elif cutlass.const_expr(self.front_bytes > 0 and logical < 16):
            front = a - self.z_base
            ad = Int64(((front >> 4) & 0x3FFF) + (logical - 14) * 2) | Int64(_SW64_DESC)
            _tcgen05_gemm(acc, ad, bd, sa, sb, k * 4 + byte, byte, False, width)
        else:
            g = logical - self.ts_shift
            za = a + (g // 4) * _A_BYTES
            ad = Int64(((za >> 4) & 0x3FFF) + (g % 4) * 2) | Int64(_SW128_DESC)
            _tcgen05_gemm(acc, ad, bd, sa, sb, k * 4 + byte, byte, False, width)

    @cute.jit
    def _tail_mma(self, tbase, acc, a, bd, sa, sb, k: cutlass.Constexpr, byte: cutlass.Constexpr, width):
        group = (k - self.tail_start) * 4 + byte - self.tail_sm
        if cutlass.const_expr(group >= 0):
            col = self.down_n + group * 8 + _TAIL_GAP * int(group >= self.tail_groups)
            _tcgen05_gemm(acc, tbase + col, bd, sa, sb, k * 4 + byte, byte, True, width)
        else:
            tile = a + k * _A_BYTES
            ad = Int64(((tile >> 4) & 0x3FFF) + byte * 2) | Int64(_SW64_DESC)
            _tcgen05_gemm(acc, ad, bd, sa, sb, k * 4 + byte, byte, False, width)

    @cute.jit
    def _mma_strip(
        self,
        base,
        tbase,
        a,
        tile,
        acc,
        sf,
        sa,
        sb,
        slot,
        bar,
        j: cutlass.Constexpr,
        k: cutlass.Constexpr,
        first: cutlass.Constexpr,
        narrow_gate: cutlass.Constexpr = False,
        output_width=None,
    ):
        # Weight and scale indices follow physical strips even when X is read in reverse.
        if cutlass.const_expr(first and self.reuse_scales):
            sa = tbase + self.fc1_scale_cols[j]
        elif cutlass.const_expr(first and self.xs_tail > 0 and j >= self.x_atoms - self.xs_tail):
            sa = tbase + self.z_col - (self.x_atoms - j) * 4
        elif cutlass.const_expr(first and self.pin_xs and j >= self.x_atoms - 2):
            sa = tbase + self.z_col - 8 + (j - (self.x_atoms - 2)) * 4
        else:
            _copy_sf(sa, sf + j * _SF_BYTES)
        n = 2 * self.gate_tail if narrow_gate else self.n
        if cutlass.const_expr(not first and self.inline_tail):
            n = output_width
        free_base = self.up_free if first else self.b_free
        if cutlass.const_expr(first):
            b = base + self.up_base + slot * self.b_bytes
        else:
            b = base + self.b_base + slot * self.down_bytes
            if cutlass.const_expr(self.down128):
                n = self.down_n
                # The high half also holds the unpaired final strip.
                if cutlass.const_expr(k % 2 or k + 1 == self.zt):
                    b += self.down_bytes // 2
                    sb += 4
        for byte in cutlass.range_constexpr(self._mm_count(j, first)):
            bd = Int64(((b >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
            if cutlass.const_expr(first and self.x_tmem and j == self.cache_len):
                at = tbase + self.tx_col + byte * 8
                _tcgen05_gemm(acc, at, bd, sa, sb, k * 4 + byte, byte, True, n)
            elif cutlass.const_expr(first and self.suffix and j == self.cache_len):
                adr = base + self.x_end
                sw = _SW32_DESC if self.suffix == 32 else _SW64_DESC
                col = byte
                if cutlass.const_expr(byte == 2):
                    adr += 64 * _M
                    sw = _SW32_DESC
                    col = 0
                ad = Int64(((adr >> 4) & 0x3FFF) + 2 * col) | Int64(sw)
                _tcgen05_gemm(acc, ad, bd, sa, sb, k * 4 + byte, byte, False, n)
            elif cutlass.const_expr(not first and self.front_split and k == self.ts):
                if cutlass.const_expr(byte < 2):
                    ad = Int64(((base >> 4) & 0x3FFF) + byte * 2) | Int64(_SW64_DESC)
                    _tcgen05_gemm(acc, ad, bd, sa, sb, k * 4 + byte, byte, False, n)
                else:
                    at = tbase + self.z_col - (4 - byte) * 8
                    _tcgen05_gemm(acc, at, bd, sa, sb, k * 4 + byte, byte, True, n)
            elif cutlass.const_expr(not first and k >= self.tail_start):
                self._tail_mma(tbase, acc, a, bd, sa, sb, k, byte, n)
            elif cutlass.const_expr(not first and self.ts_shift > 0):
                self._shifted_mma(tbase, acc, a, bd, sa, sb, k, byte, n)
            elif cutlass.const_expr(not first and k * 4 + byte == self.overflow_group):
                _tcgen05_gemm(acc, tbase + self.overflow_col, bd, sa, sb, k * 4 + byte, byte, True, n)
            elif cutlass.const_expr(not first and k < self.ts):
                at = tbase + self.z_col + k * 32 + byte * 8
                _tcgen05_gemm(acc, at, bd, sa, sb, k * 4 + byte, byte, True, n)
            else:
                ap = a + tile * _A_BYTES
                ad = Int64(((ap >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                _tcgen05_gemm(acc, ad, bd, sa, sb, k * 4 + byte, byte, False, n)
        if cutlass.const_expr(first or not self.down128 or k % 2 or k + 1 == self.zt):
            tcgen05_fence_before()
            _done(bar + free_base + slot, Int32(self.weight_senders))

    @cute.jit
    def _split_fc1(self, ring_mask, base, tbase, bar, mask, pos, step, seq):
        # Each half completes its own K reduction. One weight ticket
        # supplies two K128 strips, with one SFB atom per strip.
        for index in cutlass.range(2 * self.fc1_steps, unroll=1):
            half = index & 1
            panel = index >> 1
            turn = step + panel
            start = pos + index * (self.xt // 2)
            for j in cutlass.range_constexpr(self.xt):
                if cutlass.const_expr(j % 2 == 0):
                    slot, _, sb = self._stage_packet(ring_mask, base, tbase, bar, start + j // 2, True)
                if index == 0:
                    _wait(bar + self.late_ready + j, seq & 1)
                    tcgen05_fence_after()
                    if cutlass.const_expr(self.reuse_scales):
                        _copy_sf(tbase + self.fc1_scale_cols[j], base + self.xs_base + j * _SF_BYTES)
                if cutlass.const_expr(j == 0):
                    _wait(bar + self.acc_free + half, (turn & 1) ^ 1)
                    tcgen05_fence_after()
                if cutlass.const_expr(self.reuse_scales):
                    sa = tbase + self.fc1_scale_cols[j]
                else:
                    sa = tbase + self.sfa + 4 * (j & 1)
                    _copy_sf(sa, base + self.xs_base + j * _SF_BYTES)
                a = base + self.x_base + j * _A_BYTES
                b = base + self.up_base + slot * self.b_bytes + (j % 2) * (self.b_bytes // 2)
                for byte in cutlass.range_constexpr(4):
                    ad = Int64(((a >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                    bd = Int64(((b >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                    _tcgen05_gemm(
                        tbase + half * self.half,
                        ad,
                        bd,
                        sa,
                        sb + (j % 2) * 4,
                        j * 4 + byte,
                        byte,
                        False,
                        self.half,
                    )
                if cutlass.const_expr(j % 2 == 1):
                    tcgen05_fence_before()
                    _done(bar + self.up_free + slot, Int32(self.weight_senders))
            if half == 1:
                _done(bar + self.acc_ready + (turn & 3), mask)
            elif panel < (self.fc1_steps if self.early_tail else self.delayed):
                # Deferred packets stay in registers until the last full
                # FC1 result protects the shared X storage from early reuse.
                _done(bar + self.prefix_ready, mask)

    @cute.jit
    def _split_fc2(self, ring_mask, base, tbase, bar, mask, pos, step, seq):
        """Uniform-N128 split FC2: P0_lo -> P0_hi -> P1_lo -> P1_hi with zero shape transitions."""
        a = base + self.z_base
        sf = base + self.zs_base
        for index in cutlass.range(2 * self.fc2_steps, unroll=1):
            half = index & 1
            panel = index >> 1
            turn = step + panel
            start = pos + index * (self.zt // 2)
            acc = tbase + half * 128
            # Packets 0..2 cover TMEM Z strips j=0..5 (unroll=1 keeps REG<=96, STACK=0).
            for pkt in cutlass.range(3, unroll=1):
                slot, _, sb = self._stage_packet(ring_mask, base, tbase, bar, start + pkt, False)
                if pkt == 0:
                    _wait(bar + self.acc_free + half, (turn & 1) ^ 1)
                    tcgen05_fence_after()
                b0 = base + self.b_base + slot * self.b_bytes
                for pair in cutlass.range_constexpr(2):
                    j = pkt * 2 + pair
                    if index == 0:
                        _wait(bar + self.z_ready + j, seq & 1)
                        _acquire_smem()
                        tcgen05_fence_after()
                    sa = tbase + self.sfa + 4 * pair
                    _copy_sf(sa, sf + j * _SF_BYTES)
                    bp = b0 + pair * (self.b_bytes // 2)
                    for byte in cutlass.range_constexpr(4):
                        bd = Int64(((bp >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                        at = tbase + self.z_col + j * 32 + byte * 8
                        _tcgen05_gemm(acc, at, bd, sa, sb + pair * 4, j * 4 + byte, byte, True, 128)
                tcgen05_fence_before()
                _done(bar + self.b_free + slot, Int32(self.weight_senders))
            # Packet 3 bridges j=6 (TMEM) and j=7 (SMEM).
            slot, _, sb = self._stage_packet(ring_mask, base, tbase, bar, start + 3, False)
            b0 = base + self.b_base + slot * self.b_bytes
            if index == 0:
                _wait(bar + self.z_ready + 6, seq & 1)
                _acquire_smem()
                tcgen05_fence_after()
            sa0 = tbase + self.sfa
            _copy_sf(sa0, sf + 6 * _SF_BYTES)
            for byte in cutlass.range_constexpr(4):
                bd = Int64(((b0 >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                _tcgen05_gemm(acc, tbase + self.z_col + 6 * 32 + byte * 8, bd, sa0, sb, 24 + byte, byte, True, 128)
            if index == 0:
                _wait(bar + self.z_ready + 7, seq & 1)
                _acquire_smem()
                tcgen05_fence_after()
            sa1 = tbase + self.sfa + 4
            _copy_sf(sa1, sf + 7 * _SF_BYTES)
            bp1 = b0 + (self.b_bytes // 2)
            ap7 = a + 7 * _A_BYTES
            for byte in cutlass.range_constexpr(4):
                bd = Int64(((bp1 >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                ad = Int64(((ap7 >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                _tcgen05_gemm(acc, ad, bd, sa1, sb + 4, 28 + byte, byte, False, 128)
            tcgen05_fence_before()
            _done(bar + self.b_free + slot, Int32(self.weight_senders))
            # Packets 4..7 cover SMEM Z strips j=8..15; final half retires aliased X slots.
            for pkt in cutlass.range(4, 8, unroll=1):
                slot, _, sb = self._stage_packet(ring_mask, base, tbase, bar, start + pkt, False)
                b0 = base + self.b_base + slot * self.b_bytes
                for pair in cutlass.range_constexpr(2):
                    j = pkt * 2 + pair
                    if index == 0:
                        if j <= self.delayed:
                            _wait(bar + self.z_ready + j, seq & 1)
                            _acquire_smem()
                            tcgen05_fence_after()
                    sa = tbase + self.sfa + 4 * pair
                    _copy_sf(sa, sf + j * _SF_BYTES)
                    bp = b0 + pair * (self.b_bytes // 2)
                    ap = a + j * _A_BYTES
                    for byte in cutlass.range_constexpr(4):
                        bd = Int64(((bp >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                        ad = Int64(((ap >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                        _tcgen05_gemm(acc, ad, bd, sa, sb + pair * 4, j * 4 + byte, byte, False, 128)
                    if index == 2 * self.fc2_steps - 1:
                        if j >= self.delayed:
                            _done(bar + self.late_free + 1 + (j - self.delayed), mask)
                tcgen05_fence_before()
                _done(bar + self.b_free + slot, Int32(self.weight_senders))
            if half == 0:
                _done(bar + self.low_ready, mask)
            else:
                _done(bar + self.acc_ready + (turn & 3), mask)

    @cute.jit
    def _product(
        self,
        ring_mask,
        base,
        tbase,
        bar,
        mask,
        pos,
        step,
        seq,
        first: cutlass.Constexpr,
    ):
        panels = self.x_panels if first else self.fc2_steps
        if cutlass.const_expr(first and self.split_fc1):
            self._split_fc1(ring_mask, base, tbase, bar, mask, pos, step, seq)
        elif cutlass.const_expr(not first and self.edge_down):
            self._split_fc2(ring_mask, base, tbase, bar, mask, pos, step, seq)
        elif cutlass.const_expr(first and self.pair_fc1):
            for p in cutlass.range(self.full_pairs, unroll=1):
                self._panel(ring_mask, base, tbase, bar, mask, pos, step, seq, p, True, False, True)
            if cutlass.const_expr(self.gate_tail != 0):
                self._panel(
                    ring_mask,
                    base,
                    tbase,
                    bar,
                    mask,
                    pos,
                    step,
                    seq,
                    Int32(self.full_pairs),
                    True,
                    False,
                    True,
                    True,
                )
            if cutlass.const_expr(self.pairs < panels):
                for p in cutlass.range(self.pairs, panels, unroll=1):
                    self._panel(ring_mask, base, tbase, bar, mask, pos, step, seq, p, True, False)
        elif cutlass.const_expr(first and self.snake):
            for pair in cutlass.range((panels + 1) // 2, unroll=1):
                self._panel(
                    ring_mask,
                    base,
                    tbase,
                    bar,
                    mask,
                    pos,
                    step,
                    seq,
                    pair * 2,
                    True,
                    False,
                )
                if pair * 2 + 1 < panels:
                    self._panel(
                        ring_mask,
                        base,
                        tbase,
                        bar,
                        mask,
                        pos,
                        step,
                        seq,
                        pair * 2 + 1,
                        True,
                        True,
                    )
        else:
            full = panels - 1 if cutlass.const_expr(not first and self.down_tail) else panels
            for panel in cutlass.range(full, unroll=1):
                self._panel(
                    ring_mask,
                    base,
                    tbase,
                    bar,
                    mask,
                    pos,
                    step,
                    seq,
                    panel,
                    first,
                    False,
                )
            if cutlass.const_expr(not first and self.down_tail):
                self._narrow(base, tbase, bar, mask, pos, step, seq)

    @cute.jit
    def _narrow_packet(self, base, tbase, bar, start, sf, j, packet, pair: cutlass.Constexpr):
        ticket = Uint32(start + packet)
        slot = Int32(ticket % Uint32(self.stages))
        if cutlass.const_expr(pair == 0):
            _wait(
                bar + self.b_ready + slot,
                Int32((ticket // Uint32(self.stages)) & Uint32(1)),
            )
        # Order these scale copies after the MMAs of the previous strip.
        tcgen05_fence_after()
        sslot = Int32(Uint32(start + j) % Uint32(self.sf_slots))
        sa = tbase + self.sfa + 4 * sslot
        sb = tbase + self.sfb + 8 * sslot
        _copy_sf(sb, base + self.bs_base + slot * self.bs_bytes + pair * _SF_BYTES)
        _copy_sf(sa, sf + j * _SF_BYTES)
        b = base + self.b_base + slot * self.b_bytes + pair * (48 * _K_BYTES)
        return slot, sa, sb, b

    @cute.jit
    def _narrow(self, base, tbase, bar, mask, pos, step, seq):
        """Final output panel with 96 valid columns: N96 MMAs, two K strips per B stage."""
        panel = self.fc2_steps - 1
        a = base + self.z_base
        sf = base + self.zs_base
        turn = step + panel
        free_turn = turn
        if cutlass.const_expr(self.borrow and self.pairs % 2):
            # The upper slot handled an odd number of releases per FC1.
            free_turn = turn - (seq + 1) * self.pairs
        _wait(bar + self.acc_free + turn % self.acc_slots, ((free_turn // self.acc_slots) & 1) ^ 1)
        tcgen05_fence_after()
        acc = tbase + (turn % self.acc_slots) * self.n
        start = pos + self.full_down
        # Iterating the uniform TMEM prefix keeps the tail descriptors
        # from remaining live across the whole projection.
        packets = self.ts // 2 if self.acc_slots == 1 else 0
        if cutlass.const_expr(packets > 0):
            for packet in cutlass.range(packets, unroll=1):
                for pair in cutlass.range_constexpr(2):
                    j = packet * 2 + pair
                    slot, sa, sb, b = self._narrow_packet(base, tbase, bar, start, sf, j, packet, pair)
                    for byte in cutlass.range_constexpr(4):
                        bd = Int64(((b >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                        at = tbase + self.z_col + j * 32 + byte * 8
                        _tcgen05_gemm(acc, at, bd, sa, sb, j * 4 + byte, byte, True, 96)
                    tcgen05_fence_before()
                    if cutlass.const_expr(pair == 1):
                        _done(bar + self.b_free + slot, Int32(self.weight_senders))
        for j in cutlass.range_constexpr(2 * packets, self.zt):
            pair = j % 2
            slot, sa, sb, b = self._narrow_packet(base, tbase, bar, start, sf, j, j // 2, pair)
            for byte in cutlass.range_constexpr(self._mm_count(j, False)):
                bd = Int64(((b >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                if cutlass.const_expr(j >= self.tail_start):
                    self._tail_mma(tbase, acc, a, bd, sa, sb, j, byte, 96)
                elif cutlass.const_expr(self.ts_shift > 0):
                    self._shifted_mma(tbase, acc, a, bd, sa, sb, j, byte, 96)
                elif cutlass.const_expr(j * 4 + byte == self.overflow_group):
                    _tcgen05_gemm(acc, tbase + self.overflow_col, bd, sa, sb, j * 4 + byte, byte, True, 96)
                elif cutlass.const_expr(j < self.ts):
                    at = tbase + self.z_col + j * 32 + byte * 8
                    _tcgen05_gemm(acc, at, bd, sa, sb, j * 4 + byte, byte, True, 96)
                else:
                    ap = a + j * _A_BYTES
                    ad = Int64(((ap >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                    _tcgen05_gemm(acc, ad, bd, sa, sb, j * 4 + byte, byte, False, 96)
            tcgen05_fence_before()
            if cutlass.const_expr(pair == 1 or j == self.zt - 1):
                _done(bar + self.b_free + slot, Int32(self.weight_senders))
            if cutlass.const_expr(self.retire[j] != 0):
                for r in cutlass.range_constexpr(self.late_slots):
                    if cutlass.const_expr(self.retire[j] & (1 << r)):
                        _done(bar + self.late_free + r, mask)
        _done(bar + self.acc_ready + turn % 4, mask)

    @cute.jit
    def _sweep_strip(
        self,
        base,
        tbase,
        a,
        tile,
        acc,
        sf,
        sa,
        sb,
        slot,
        bar,
        k: cutlass.Constexpr,
        panel,
        narrow_gate: cutlass.Constexpr = False,
    ):
        reverse = self.xt - 1 - k
        # Only the boundary strips depend on the true width or a pinned scale.
        special = (self.dim % _K_BYTES != 0 and min(k, reverse) == 0) or (
            (self.pin_xs and max(k, reverse) >= self.x_atoms - 2)
            or (self.xs_tail > 0 and max(k, reverse) >= self.x_atoms - self.xs_tail)
        )
        if cutlass.const_expr(special):
            if (panel & 1) != 0:
                self._mma_strip(
                    base, tbase, a, tile, acc, sf, sa, sb, slot, bar, reverse, k, True, narrow_gate
                )
            else:
                self._mma_strip(base, tbase, a, tile, acc, sf, sa, sb, slot, bar, k, k, True, narrow_gate)
        else:
            scale = sf + (panel & 1) * ((reverse - k) * _SF_BYTES)
            self._mma_strip(base, tbase, a, tile, acc, scale, sa, sb, slot, bar, k, k, True, narrow_gate)

    @cute.jit
    def _stream_x(
        self,
        ring_mask,
        base,
        tbase,
        bar,
        mask,
        acc,
        start,
        seq,
        panel,
        backward: cutlass.Constexpr,
        paired: cutlass.Constexpr,
        narrow_gate: cutlass.Constexpr,
    ):
        # Adjacent panels of the same direction often have the same schedule.
        word = Uint64(self.stream_words[int(backward)][0])
        shift = Int32(self.stream_words[int(backward)][1])
        delta = 1 if self.pair_fc1 else 2
        for p in cutlass.range_constexpr(delta + int(backward), self.x_panels, delta):
            if cutlass.const_expr(self.stream_words[p] != self.stream_words[p - delta]):  # noqa: SIM102 - Static schedule change, runtime panel.
                if panel >= p:
                    word = Uint64(self.stream_words[p][0])
                    shift = Int32(self.stream_words[p][1])
        epoch = (seq & 1) * self.flip
        a = base + self.x_base
        stride = 2 if paired else 1
        for t in cutlass.range(self.stream_strips, unroll=2):
            slot, sa, sb = self._stage_packet(ring_mask, base, tbase, bar, start + t * stride, True)
            rslot, phase, word = self._next_x(word, shift, epoch)
            _wait(bar + self.x_ready + rslot, phase)
            tcgen05_fence_after()
            index = self.cache_len - 1 - self.pool - t if backward else self.pool + t
            if cutlass.const_expr(self.pair_fc1):
                index += (panel & 1) * (self.xt - 1 - 2 * index)
            sf = base + self.xs_base + index * _SF_BYTES
            # The scale pointer is already advanced. Each interior strip
            # has four K32 MMAs and always accumulates into a live panel.
            self._mma_strip(base, tbase, a, rslot - self.expiring, acc, sf, sa, sb, slot, bar, 0, 1, True)
            if cutlass.const_expr(paired):
                slot2, sa2, sb2 = self._stage_packet(ring_mask, base, tbase, bar, start + t * 2 + 1, True)
                self._mma_strip(
                    base,
                    tbase,
                    a,
                    rslot - self.expiring,
                    tbase + (self.tail_pitch if narrow_gate else self.acc_pitch) - (acc - tbase),
                    sf,
                    sa2,
                    sb2,
                    slot2,
                    bar,
                    0,
                    1,
                    True,
                    narrow_gate,
                )
            _done(bar + self.x_free + rslot, mask)

    @cute.jit
    def _edge_strip(self, base, tbase, a, sf, sa, sb, slot, bar, mask, turn, panel, j: cutlass.Constexpr):
        # Both subpanels share one weight ticket, both scale atoms, and a
        # single Z strip. Wait for high columns only when they are needed.
        _copy_sf(sa, sf + j * _SF_BYTES)
        b = base + self.b_base + slot * self.b_bytes
        for side in cutlass.range_constexpr(2):
            width = self.n - 128 if side else 128
            if cutlass.const_expr(side == 1 and j == 0):  # noqa: SIM102 - Static and runtime guards.
                if panel != 0:
                    _wait(bar + self.acc_free + int(self.stagger_down), (turn & 1) ^ 1)
                    tcgen05_fence_after()
            for byte in cutlass.range_constexpr(self._mm_count(j, False)):
                bd = Int64((((b + side * (64 * _K_BYTES)) >> 4) & 0x3FFF) + 2 * byte) | Int64(_SW128_DESC)
                if cutlass.const_expr(j >= self.tail_start):
                    self._tail_mma(tbase, tbase + side * 128, a, bd, sa, sb + side * 4, j, byte, width)
                elif cutlass.const_expr(j == 0):
                    at = tbase + self.z_col + byte * 8
                    _tcgen05_gemm(tbase + side * 128, at, bd, sa, sb + side * 4, byte, byte, True, width)
                else:
                    ap = a + j * _A_BYTES
                    ad = Int64(((ap >> 4) & 0x3FFF) + byte * 2) | Int64(_SW128_DESC)
                    _tcgen05_gemm(tbase + side * 128, ad, bd, sa, sb + side * 4, j * 4 + byte, byte, False, width)
            if cutlass.const_expr(side == 0 and j > 0):
                tcgen05_fence_before()
                _done(bar + self.low_ready, mask)
        tcgen05_fence_before()
        _done(bar + self.b_free + slot, Int32(self.weight_senders))

    @cute.jit
    def _panel(
        self,
        ring_mask,
        base,
        tbase,
        bar,
        mask,
        pos,
        step,
        seq,
        panel,
        first: cutlass.Constexpr,
        backward: cutlass.Constexpr,
        paired: cutlass.Constexpr = False,
        narrow_gate: cutlass.Constexpr = False,
    ):
        output_width = None
        if cutlass.const_expr(not first and self.inline_tail):
            output_width = self.n - self.half * Int32(panel == self.fc2_steps - 1)
        strips = self.xt if first else self.zt
        a = base + self.x_base if first else base + self.z_base
        sf = base + self.xs_base if first else base + self.zs_base
        stride = 2 if paired else 1
        seqno = panel * stride
        if cutlass.const_expr(first and self.pair_fc1 and not paired):
            seqno = panel + self.pairs
        turn = step + seqno
        if cutlass.const_expr(self.acc_slots == 2 and not paired):
            _wait(bar + self.acc_free + turn % self.acc_slots, ((turn // self.acc_slots) & 1) ^ 1)
            tcgen05_fence_after()
        acc = tbase + (turn % self.acc_slots) * self.n
        if cutlass.const_expr(first and self.short_swap):
            second = Int32(panel < self.swap_end) * ((panel & 1) ^ 1)
            acc += second * self.acc_pitch
        if cutlass.const_expr(paired and self.borrow):
            # Read the borrowed tile first in the final pair, freeing its
            # columns for the FIFO before the final accumulator is read.
            upper_first = Int32(panel == self.full_pairs - 1)
            acc += upper_first * self.acc_pitch
        packed_down = not first and self.down128
        start = pos + seqno * (self.narrow_steps if packed_down else strips)
        # Keep the two irregular ends static. A separately stored X tail
        # precedes the slot schedule on panels that traverse K in reverse.
        count = self.stream_strips if first else 0
        split = self.pool + int(backward and self.xt != self.cache_len)
        for u in cutlass.range_constexpr(strips - count):
            if cutlass.const_expr(count and u == split):
                self._stream_x(
                    ring_mask,
                    base,
                    tbase,
                    bar,
                    mask,
                    acc,
                    start + split * stride,
                    seq,
                    panel,
                    backward,
                    paired,
                    narrow_gate,
                )
            k = u + count if u >= split else u
            j = strips - 1 - k if backward else k
            if cutlass.const_expr(not packed_down or k % 2 == 0):
                ticket = start + (k // 2 if packed_down else k * stride)
                slot, sa, sb = self._stage_packet(ring_mask, base, tbase, bar, ticket, first)
            tile = Int32(j)
            if cutlass.const_expr(first and self.x_tmem and j == self.cache_len):  # noqa: SIM102 - Separate static and runtime predicates.
                if panel == 0:
                    _wait(bar + self.tx_ready, seq & 1)
                    tcgen05_fence_after()
            if cutlass.const_expr(first and self.resident):
                warm = self.early_pins
                if cutlass.const_expr(j < warm):
                    tile = Int32(j + self.late)
                else:
                    tile = Int32(j - warm)
                    if panel == 0:
                        _wait(bar + self.late_ready + j - warm, seq & 1)
                        tcgen05_fence_after()
                        if cutlass.const_expr(self.reuse_scales):
                            # All FC1 panels read the same four input scales.
                            _copy_sf(tbase + self.fc1_scale_cols[j], sf + j * _SF_BYTES)
            if cutlass.const_expr(not first):
                wait_for_z = j <= self.delayed or (self.early_z and j == self.final_strip)
                if cutlass.const_expr(wait_for_z):  # noqa: SIM102 - Separate static and runtime predicates.
                    if panel == 0:
                        signal = self.z_finish if self.early_z and j > self.delayed else self.z_ready + j
                        _wait(bar + signal, seq & 1)
                        _acquire_smem()
                        tcgen05_fence_after()
            elif cutlass.const_expr(self.snake and j < self.cache_len):
                pointer_k = k - int(backward and self.cache_len != self.xt)
                word = self.at_odd[pointer_k] if backward else self.at_even[pointer_k]
                shift = (panel >> 1) * _SLOT_BITS
                if cutlass.const_expr(self.pair_fc1):
                    bits = self.slot_bits
                    if cutlass.const_expr(self.x_panels * bits <= 32):
                        rslot = Int32(
                            (Uint32(self.x_map[pointer_k]) >> (panel * bits)) & Uint32((1 << bits) - 1)
                        )
                    else:
                        rslot = Int32(
                            (Uint64(self.x_map[pointer_k]) >> (panel * bits)) & Uint64((1 << bits) - 1)
                        )
                elif cutlass.const_expr(self.fc1_steps > 2 * (32 // _SLOT_BITS)):
                    rslot = Int32((Uint64(word) >> shift) & Uint64(_SLOT_MASK))
                else:
                    rslot = Int32((Uint32(word) >> shift) & Uint32(_SLOT_MASK))
                tile = rslot - self.expiring
                if cutlass.const_expr(self.loads[pointer_k] != 0):  # noqa: SIM102 - Separate static and runtime predicates.
                    if (Int32(self.loads[pointer_k]) & (Int32(1) << panel)) != 0:
                        ph = (
                            (Int32(self.parity[pointer_k]) >> panel) ^ (((seq & 1) * self.flip) >> rslot)
                        ) & 1
                        _wait(bar + self.x_ready + rslot, ph)
                        tcgen05_fence_after()
            # For paired panels wait only after the first weight and
            # scale transfers. Each slot has an independent release.
            if cutlass.const_expr(self.acc_slots == 2 and paired and u == 0):
                _wait(bar + self.acc_free + turn % 2, ((turn // 2) & 1) ^ 1)
                tcgen05_fence_after()
            if cutlass.const_expr(self.acc_slots == 1 and u == 0):
                # Stage the first weight scales and acquire X or Z while
                # consumers finish reading the previous accumulator.
                low_turn = step + panel
                high_epoch = Int32(0)
                if cutlass.const_expr(self.borrow and self.pairs % 2):
                    # The high slot receives one release per pair. Count
                    # this task's pairs too when acquiring the low slot for FC2.
                    high_epoch = seq & 1
                    low_turn ^= high_epoch ^ int(not first)
                if cutlass.const_expr(first and self.short_swap):
                    epoch = (step & 1) * (1 - second) + (panel >> 1)
                    if panel >= self.swap_end:
                        epoch = low_turn
                    _wait(bar + self.acc_free + second, (epoch & 1) ^ 1)
                    # The first FIFO pop can overwrite any of the high
                    # columns. Join all readers before signaling that panel.
                    if panel == self.swap_end:
                        _wait(bar + self.acc_free + 1, Int32(1))
                elif cutlass.const_expr(paired):
                    # Acquire the actual first slot now. The two slots may
                    # have different phases after a single-slot FC2.
                    low_phase = (low_turn & 1) ^ 1
                    high_phase = (panel & 1) ^ high_epoch ^ 1
                    exchange = upper_first & (low_phase ^ high_phase)
                    _wait(bar + self.acc_free + upper_first, low_phase ^ exchange)
                elif cutlass.const_expr(not first and self.divide_down):
                    # Consume every low credit, including across tasks and
                    # before the N96 tail, which also needs the full credit.
                    down_turn = seq * self.fc2_steps + panel
                    _wait(bar + self.low_free, (down_turn & 1) ^ 1)
                    full_wait = panel == 0
                    if cutlass.const_expr(self.inline_tail):
                        full_wait = full_wait | (panel == self.fc2_steps - 1)
                    if full_wait:
                        _wait(bar + self.acc_free, (low_turn & 1) ^ 1)
                else:
                    _wait(bar + self.acc_free, (low_turn & 1) ^ 1)
                    if cutlass.const_expr(self.split_fc1 and not self.edge_down):
                        # Both FC2 panels write the full accumulator.
                        _wait(bar + self.acc_free + 1, (low_turn & 1) ^ 1)
                    elif cutlass.const_expr(self.stagger_down):
                        # All FC1 warps read both halves. Join them before
                        # another FC1 panel or the very first FC2 write.
                        if cutlass.const_expr(first):  # noqa: SIM114 - Separate static and runtime guards.
                            _wait(bar + self.acc_free + 1, (low_turn & 1) ^ 1)
                        elif panel == 0:
                            _wait(bar + self.acc_free + 1, (low_turn & 1) ^ 1)
                    if cutlass.const_expr(first and self.borrow):  # noqa: SIM102 - Keep static and runtime predicates separate.
                        if panel == self.pairs:
                            _wait(bar + self.acc_free + 1, high_epoch ^ (self.pairs & 1) ^ 1)
                tcgen05_fence_after()
            if cutlass.const_expr(not first and self.split_edges and (j == 0 or j == self.zt - 1)):
                phase = turn
                if cutlass.const_expr(self.borrow and self.pairs % 2):
                    phase ^= (seq & 1) ^ 1
                if cutlass.const_expr(self.inline_tail):
                    if panel == self.fc2_steps - 1:
                        self._mma_strip(
                            base,
                            tbase,
                            a,
                            tile,
                            acc,
                            sf,
                            sa,
                            sb,
                            slot,
                            bar,
                            j,
                            k,
                            first,
                            output_width=output_width,
                        )
                        if cutlass.const_expr(j > 0):
                            _done(bar + self.low_ready, mask)
                    else:
                        self._edge_strip(base, tbase, a, sf, sa, sb, slot, bar, mask, phase, panel, j)
                else:
                    self._edge_strip(base, tbase, a, sf, sa, sb, slot, bar, mask, phase, panel, j)
            elif cutlass.const_expr(first and self.pair_fc1):
                self._sweep_strip(base, tbase, a, tile, acc, sf, sa, sb, slot, bar, k, panel)
            else:
                self._mma_strip(
                    base, tbase, a, tile, acc, sf, sa, sb, slot, bar, j, k, first, output_width=output_width
                )
            if cutlass.const_expr(paired):
                # Nothing in the last weight strip of the second panel
                # reads the first accumulator. Start draining it now.
                if cutlass.const_expr(k + 1 == self.xt):
                    _done(bar + self.acc_ready + turn % 4, mask)
                slot2, sa2, sb2 = self._stage_packet(ring_mask, base, tbase, bar, start + k * 2 + 1, True)
                if cutlass.const_expr(self.acc_slots == 2 and k == 0):
                    _wait(bar + self.acc_free + ((turn + 1) & 1), (((turn + 1) // 2) & 1) ^ 1)
                    tcgen05_fence_after()
                elif cutlass.const_expr(self.borrow and k == 0):
                    _wait(bar + self.acc_free + (upper_first ^ 1), high_phase ^ exchange)
                    tcgen05_fence_after()
                acc2 = tbase + (self.tail_pitch if narrow_gate else self.acc_pitch) - (acc - tbase)
                self._sweep_strip(base, tbase, a, tile, acc2, sf, sa2, sb2, slot2, bar, k, panel, narrow_gate)
            if cutlass.const_expr(not first and self.retire[j] != 0):  # noqa: SIM102 - Separate static and runtime predicates.
                if panel == self.fc2_steps - 1:
                    for r in cutlass.range_constexpr(self.late_slots):
                        if cutlass.const_expr(self.retire[j] & (1 << r)):
                            _done(bar + self.late_free + r, mask)
            if cutlass.const_expr(first and self.snake and j < self.cache_len):
                releases = self.releases[pointer_k]
                if cutlass.const_expr(releases != 0):  # noqa: SIM102 - Separate static and runtime predicates.
                    if (Int32(releases) & (Int32(1) << panel)) != 0:
                        _done(bar + self.x_free + rslot, mask)
        if cutlass.const_expr(paired):
            _done(bar + self.acc_ready + (turn + 1) % 4, mask)
        else:
            _done(bar + self.acc_ready + turn % 4, mask)

    @cute.jit
    def _publish(self, bar, meta, seq, expert, begin, valid):
        with cute.arch.elect_one():
            slot = seq & (_META_SLOTS - 1)
            # Only overwrite a slot after all the readers of its
            # preceding generation have fetched their fields.
            _queue_wait(bar + self.q_free + slot, ((seq >> _META_SHIFT) & 1) ^ 1)
            meta[3 * slot] = expert
            meta[3 * slot + 1] = begin
            meta[3 * slot + 2] = valid
            cute.arch.mbarrier_arrive(bar + self.q_ready + slot)

    @cute.jit
    def _read_item(self, bar, meta, seq, defer: cutlass.Constexpr = False):
        slot = seq & (_META_SLOTS - 1)
        _queue_wait(bar + self.q_ready + slot, (seq >> _META_SHIFT) & 1)
        expert = meta[3 * slot]
        if cutlass.const_expr(defer):
            # The consumer only needs the sentinel before the activation.
            # Keep the queue slot until both fields are consumed by FC2.
            start = Int32(0)
            valid = Int32(0)
            if expert < 0:
                cute.arch.mbarrier_arrive(bar + self.q_free + slot)
        else:
            start = meta[3 * slot + 1]
            valid = meta[3 * slot + 2]
            cute.arch.mbarrier_arrive(bar + self.q_free + slot)
        return expert, start, valid

    @cute.jit
    def _epilogue(self, tx, mProb, mOut, base, tbase, bar, meta, warp, lane, leader, total_rows):
        seq = Int32(0)
        expert, first, valid = self._read_item(bar, meta, seq, self.late_meta)
        while expert >= 0:
            step = seq * self.steps
            row = (warp & 3) * 32 + lane
            if cutlass.const_expr(self.x_tmem != 0):  # noqa: SIM102 - Separate static and runtime predicates.
                # The output drain of the preceding job already waited
                # for its final FC2 panel, after the final use of X.
                if warp < 4:
                    src = cutlass.max(Int32(0), first + cutlass.min(row, valid - 1))
                    addr = tx.iterator.toint() + Int64(src) * self.dim + self.cache_len * 128
                    loc = tbase + ((warp * 32) << 16) + self.tx_col
                    for v in cutlass.range_constexpr(self.x_tmem // 32):
                        words = _load_words(addr + 32 * v, 8)
                        _asm(
                            "tcgen05.st.sync.aligned.32x32b.x8.b32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};",
                            "r,r,r,r,r,r,r,r,r",
                            loc + v * 8,
                            *words,
                        )
                    _asm(
                        "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;",
                        "",
                    )
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        _notify(bar + self.tx_ready, leader)
            prob = Float32(0)
            if cutlass.const_expr(not self.late_meta):  # noqa: SIM102 - Separate static and runtime predicates.
                if row < valid:
                    prob = mProb[first + row].to(Float32)
            _wait(bar + self.z_free, (seq & 1) ^ 1)
            tcgen05_fence_after()
            self._drain(
                mOut,
                base,
                tbase,
                bar,
                warp,
                lane,
                leader,
                first,
                valid,
                prob,
                step,
                True,
            )
            step += self.fc1_steps
            if cutlass.const_expr(self.late_meta):
                slot = seq & (_META_SLOTS - 1)
                first = meta[3 * slot + 1]
                valid = meta[3 * slot + 2]
                cute.arch.mbarrier_arrive(bar + self.q_free + slot)
                if cutlass.const_expr(not self.direct_down):  # noqa: SIM102 - Static and runtime guards.
                    if row < valid:
                        prob = mProb[first + row].to(Float32)
            # FC1 has released the X scales, so even the end marker can
            # arrive before FC2 finishes. Keep this tile's bounds until its
            # down projection drains and only then test the next expert.
            if cutlass.const_expr(self.read_next):
                expert, _, _ = self._read_item(bar, meta, seq + 1, True)
            self._drain(
                mOut,
                base,
                tbase,
                bar,
                warp,
                lane,
                leader,
                first,
                valid,
                prob,
                step,
                False,
                total_rows,
            )
            seq += 1
            if cutlass.const_expr(not self.read_next):
                expert, first, valid = self._read_item(bar, meta, seq, self.late_meta)
        if seq > 0:
            _wait(bar + self.z_free, (seq - 1) & 1)

    @cute.jit
    def _push_packet(self, deferred: cute.Tensor, packed, packets: cutlass.Constexpr):
        for b in cutlass.range_constexpr(packets - 1):
            for j in cutlass.range_constexpr(8):
                deferred[j, b] = deferred[j, b + 1]
        for j in cutlass.range_constexpr(8):
            deferred[j, packets - 1] = packed[j]

    @cute.jit
    def _flush_shared(self, deferred: cute.Tensor, packet: cutlass.Constexpr, addr):
        for half in cutlass.range_constexpr(2):
            start = half * 4
            st_shared_v4_u32(
                addr ^ (16 * half),
                deferred[start, packet],
                deferred[start + 1, packet],
                deferred[start + 2, packet],
                deferred[start + 3, packet],
            )

    @cute.jit
    def _flush_tmem(self, deferred: cute.Tensor, packet: cutlass.Constexpr, dst):
        _asm(
            "tcgen05.st.sync.aligned.32x32b.x8.b32 [$0], {$1,$2,$3,$4,$5,$6,$7,$8};",
            "r,r,r,r,r,r,r,r,r",
            dst,
            deferred[0, packet],
            deferred[1, packet],
            deferred[2, packet],
            deferred[3, packet],
            deferred[4, packet],
            deferred[5, packet],
            deferred[6, packet],
            deferred[7, packet],
        )

    @cute.jit
    def _wait_fc1_group(self, bar, tick, wg, prefix: cutlass.Constexpr):
        if cutlass.const_expr(self.split_fc1 and (prefix or self.early_tail)):
            high = Int32(wg >= 2)
            signal = self.prefix_ready + high * (self.acc_ready + (tick & 3) - self.prefix_ready)
            # All sixteen low halves advance the same barrier.
            phase_tick = tick
            _wait(bar + signal, (phase_tick >> (high * 2)) & 1)
        else:
            _wait(bar + self.acc_ready + (tick & 3), (tick >> 2) & 1)

    @cute.jit
    def _read_fc1_group(self, tm, scale, bar, leader, tick, wg, prefix: cutlass.Constexpr):
        self._wait_fc1_group(bar, tick, wg, prefix)
        tcgen05_fence_after()
        return self._consume_fc1_group(tm, scale, bar, leader, wg)

    @cute.jit
    def _consume_fc1_group(self, tm, scale, bar, leader, wg):
        values = _read_acc(tm, 0)
        tcgen05_fence_before()
        with cute.arch.elect_one():
            _notify(bar + self.acc_free + (wg >> 1 if self.split_fc1 else 0), leader)
        return _swiglu_pack(values, scale, oai=True, clip_up=self.clip_up)

    @cute.jit
    def _drain_fc1_prefix(self, base, tbase, bar, row0, row, wg, leader, step):
        # A single TMEM read fetches matching gate and up groups. Release
        # the accumulator before activation while no deferred Z packets are live.
        tm = tbase + (row0 << 16) + wg * self.group_pitch
        word = (row & 31) * 4 + (row >> 5)
        for i in cutlass.range(self.delayed, unroll=1):
            scale = base + self.zs_base + i * _SF_BYTES + word * 4 + wg
            packed = self._read_fc1_group(tm, scale, bar, leader, step + i, wg, True)
            addr = base + self.z_base + i * _A_BYTES + row * 128 + ((wg * 2) ^ (row & 7)) * 16
            ztm = tbase + (row0 << 16) + self.z_col + i * 32 + wg * 8
            _store_z(packed, addr, ztm, i, self.ts)
            _release_smem()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                _notify(bar + self.z_ready + i, leader)

    @cute.jit
    def _finish_fc1(self, base, tbase, bar, row0, row, wg, leader, step, deferred):
        last = self.fc1_steps - 1
        tick = step + last
        if cutlass.const_expr(self.early_tail):  # noqa: SIM102 - Separate static and runtime predicates.
            # Match the last low signal, then wait for the entire panel
            # before flushing deferred values into the X allocation.
            if wg < 2:
                _wait(bar + self.prefix_ready, tick & 1)
        _wait(bar + self.acc_ready + (tick & 3), (tick >> 2) & 1)
        tcgen05_fence_after()
        # The last FC1 panel no longer needs X. Flush the pending Z packets
        # into its slots before the wide load needs their registers.
        addr = base + self.z_base + self.delayed * _A_BYTES + row * 128 + ((wg * 2) ^ (row & 7)) * 16
        for j in cutlass.range_constexpr(self.hold_panels - 1):
            self._flush_shared(deferred, j, addr + j * _A_BYTES)
        tm = tbase + (row0 << 16) + wg * self.group_pitch
        scale = base + self.zs_base + last * _SF_BYTES + ((row & 31) * 4 + (row >> 5)) * 4 + wg
        packed = self._consume_fc1_group(tm, scale, bar, leader, wg)
        dst = addr + (self.hold_panels - 1) * _A_BYTES
        st_shared_v4_u32(dst, packed[0], packed[1], packed[2], packed[3])
        st_shared_v4_u32(dst ^ 16, packed[4], packed[5], packed[6], packed[7])
        _release_smem()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            _notify(bar + self.z_ready + self.delayed, leader)

    @cute.jit
    def _drain(
        self,
        mOut,
        base,
        tbase,
        bar,
        warp,
        lane,
        leader,
        begin,
        valid,
        prob,
        step,
        hidden: cutlass.Constexpr,
        total_rows=0,
    ):
        # An even FIFO depth balances the work when a middle group
        # of 32 gate/up pairs alternates between two warpgroups.
        distance = self.groups * self.hold_panels
        packets = distance // self.consumer_groups
        pop_start = 2 * (self.full_pairs - 1) if self.borrow else self.direct_panels + self.hold_panels
        # With one pending wide panel, read all 32 pairs at once. With
        # more packets live, signal after the last partial read instead.
        split_load = (
            self.late_meta
            or self.hold_panels >= _DEEP_FIFO_PANELS
            or (self.n == 256 and self.hold_panels > 1)
        )
        release_early = (
            hidden and not self.gate_tail and (self.late_meta or (self.n == 256 and self.share_x_scales))
        )
        if cutlass.const_expr(self.short_compact):
            # The shallower FIFO leaves room to read gate and up together.
            split_load = False
            release_early = False
        panels = self.fc1_steps if hidden else self.fc2_steps
        row0 = (warp & 3) * 32
        row = row0 + lane
        wg = warp >> 2
        if cutlass.const_expr(not hidden):
            if cutlass.const_expr(self.direct_down):
                prob0 = prob1 = Float32(1.0)
            else:
                prob0 = cute.arch.shuffle_sync(prob, offset=lane & 15)
                prob1 = cute.arch.shuffle_sync(prob, offset=(lane & 15) + 16)
        stop = Int32(panels)
        start = 0
        if cutlass.const_expr(hidden and self.interleave_fc1):
            self._drain_fc1_prefix(base, tbase, bar, row0, row, wg, leader, step)
            start = self.delayed
        if cutlass.const_expr(hidden and self.staged_tail):
            stop = Int32(self.fc1_steps - 1)
            packets -= 1
        if cutlass.const_expr(hidden):
            deferred = cute.make_rmem_tensor((8, packets), Uint32)
            deferred.fill(0)
            if cutlass.const_expr(self.wide_tail):
                # The first deferred panel has no live predecessors. Seed the
                # FIFO on the right so the usual shifts preserve the flush order.
                group_tm = tbase + (row0 << 16) + wg * self.group_pitch
                row_word = (row & 31) * 4 + (row >> 5)
                group_sf = base + self.zs_base + self.delayed * _SF_BYTES + row_word * 4 + wg
                first = self._read_fc1_group(group_tm, group_sf, bar, leader, step + self.delayed, wg, False)
                for word_idx in cutlass.range_constexpr(8):
                    deferred[word_idx, packets - 1] = first[word_idx]
                start = self.delayed + 1
        if cutlass.const_expr(not hidden and self.down_tail):
            stop = Int32(self.fc2_steps - 1)
        for i in cutlass.range(start, stop, unroll=1):
            tick = step + i
            slot = tick & (self.acc_slots - 1)
            if cutlass.const_expr(hidden and self.short_swap):
                slot = Int32(i < self.swap_end) * ((i & 1) ^ 1)
            if cutlass.const_expr(hidden and self.borrow):
                slot = (i & 1) * Int32(i < 2 * self.pairs)
                slot ^= Int32((i >> 1) == self.full_pairs - 1)
            ready = bar + self.acc_ready + (tick & 3)
            if cutlass.const_expr(hidden and self.early_tail):
                self._wait_fc1_group(bar, tick, wg, False)
            elif cutlass.const_expr(not hidden and self.split_edges):
                if wg < 2:
                    down_turn = (step // self.steps) * self.fc2_steps + i
                    _wait(bar + self.low_ready, down_turn & 1)
                else:
                    _wait(ready, (tick >> 2) & 1)
            else:
                _wait(ready, (tick >> 2) & 1)
            tcgen05_fence_after()
            if cutlass.const_expr(hidden and self.early_z):  # noqa: SIM102 - Separate static and runtime predicates.
                if i == panels - 1:
                    # Register entries are right aligned until the FIFO fills.
                    for b in cutlass.range_constexpr(packets):
                        a0, a1 = self.flush0[b], self.flush1[b]
                        if cutlass.const_expr(a0 >= 0 or a1 >= 0):
                            g = a0 + wg * (a1 - a0)
                            if g >= 0:
                                addr = (
                                    base
                                    + self.z_base
                                    + (g >> 2) * _A_BYTES
                                    + row * 128
                                    + (((g & 3) * 2) ^ (row & 7)) * 16
                                )
                                st_shared_v4_u32(
                                    addr,
                                    deferred[0, b],
                                    deferred[1, b],
                                    deferred[2, b],
                                    deferred[3, b],
                                )
                                st_shared_v4_u32(
                                    addr ^ 16,
                                    deferred[4, b],
                                    deferred[5, b],
                                    deferred[6, b],
                                    deferred[7, b],
                                )
                    _release_smem()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        _notify(bar + self.z_ready + self.delayed, leader)
            tm = tbase + (row0 << 16) + slot * self.acc_pitch
            if cutlass.const_expr(self.consumer_groups == self.groups):
                left = wg
                right = wg + 1
            else:
                # Alternate ownership of the middle 64 columns.
                middle = 2 - (i & 1)
                left = wg * middle
                right = middle + wg * (self.groups - middle)
            if cutlass.const_expr(not hidden and self.down128):  # noqa: SIM102 - Static and runtime guards.
                # The third reader participates in the accumulator release
                # but has no output columns in an N128 panel.
                if wg >= 2:
                    tcgen05_fence_before()
                    with cute.arch.elect_one():
                        _notify(bar + self.acc_free + slot, leader)
                    left = right
            for c in cutlass.range(left, right, unroll=1):
                if cutlass.const_expr(hidden):
                    logical = i * self.groups + c
                    if cutlass.const_expr(self.pair_fc1):
                        source = (i & -4) + 2 * (i & 1) + ((i >> 1) & 1)
                        logical = source * self.groups + c
                        if cutlass.const_expr(self.fc1_steps > self.reordered):  # noqa: SIM102 - Keep static and runtime predicates separate.
                            if i >= self.reordered:
                                logical = i * self.groups + c
                    tile = logical >> 2
                    chunk = (logical & 3) * 2
                    addr = (
                        base + self.z_base + (logical >> 2) * _A_BYTES + row * 128 + (chunk ^ (row & 7)) * 16
                    )
                    word = (row & 31) * 4 + (row >> 5)
                    scale = base + self.zs_base + tile * _SF_BYTES + word * 4 + (logical & 3)
                    if cutlass.const_expr(self.gate_tail != 0):
                        packed = (Uint32(0),) * 8
                        if i < self.fc1_steps - 1:
                            packed = _swiglu_pack(tm + c * 32, scale, self.half, taper=self.late_meta)
                        elif c == 0:
                            packed = _swiglu_pack(
                                tbase + (row0 << 16) + self.tail_pitch,
                                scale,
                                self.gate_tail,
                                taper=self.late_meta,
                            )
                    elif cutlass.const_expr(release_early):
                        free = _bar_address(
                            bar + self.acc_free + (wg >> 1 if self.split_fc1 else slot), leader
                        )
                        packed = _swiglu_pack(
                            tm + c * self.group_pitch,
                            scale,
                            self.gate_gap,
                            taper=self.late_meta,
                            release=free,
                            oai=self.oai,
                            staged=self.staged_tail,
                            clip_up=self.clip_up,
                        )
                    elif cutlass.const_expr(split_load):
                        packed = _swiglu_pack(tm + c * 32, scale, self.half, taper=self.late_meta)
                    else:
                        v = _read_acc(tm + c * 32, self.half)
                else:
                    v = _read_16rows(tm + c * 64)
                if cutlass.const_expr(not release_early):  # noqa: SIM102 - Separate static and runtime predicates.
                    if c == right - 1:
                        tcgen05_fence_before()
                        with cute.arch.elect_one():
                            if cutlass.const_expr(self.stagger_down or self.split_fc1):
                                _notify(bar + self.acc_free + (wg >> 1), leader)
                            else:
                                if cutlass.const_expr(not hidden and self.divide_down):  # noqa: SIM102 - Static and runtime guards.
                                    if wg < 2:
                                        _notify(bar + self.low_free, leader)
                                _notify(bar + self.acc_free + slot, leader)
                if cutlass.const_expr(hidden):
                    ztm = tbase + (row0 << 16) + self.z_col + logical * 8
                    if cutlass.const_expr(not split_load):
                        packed = _swiglu_pack(v, scale)
                    if cutlass.const_expr(self.snake):
                        direct = i < self.direct_panels
                        old = logical - distance
                        if cutlass.const_expr(self.borrow):
                            limit = self.smem_stop - int(self.defer_strip)
                            direct = direct | ((i >= self.smem_first) & (i < limit))
                            # Pop in the same quartet order used for FC1.
                            issued = i - pop_start + self.direct_panels
                            src = (issued & -4) + 2 * (issued & 1) + ((issued >> 1) & 1)
                            old = src * self.groups + c
                        elif cutlass.const_expr(self.pair_fc1 and self.hold_panels % 4 != 0):
                            # A partial quartet can pop only its first direct successor.
                            old = self.direct_panels * self.groups + c
                        elif cutlass.const_expr(self.pair_fc1 and self.fc1_steps > self.reordered):
                            # A serial suffix can still pop a panel issued in quartet order.
                            raw = (i & -4) + 2 * (i & 1) + ((i >> 1) & 1)
                            if i < self.pairs * 2 + self.hold_panels:
                                old = (raw - self.hold_panels) * self.groups + c
                        if cutlass.const_expr(self.borrow or self.swap_end > pop_start):  # noqa: SIM102 - Separate static and runtime guards.
                            if i == pop_start:
                                # All readers of these 32 rows must finish
                                # their Gate/Up loads before Z reuses them.
                                _asm(f"barrier.sync $0, {self.consumer_groups * 32};", "r", (warp & 3) + 1)
                                tcgen05_fence_after()
                        if cutlass.const_expr(self.early_z):
                            direct = direct | (i == panels - 1)
                        if direct:
                            target = logical // 4
                            if cutlass.const_expr(self.overflow_group >= 0):  # noqa: SIM102 - Static guard.
                                if logical == self.overflow_group:
                                    target = Int32(0)
                                    ztm = tbase + (row0 << 16) + self.overflow_col
                            if cutlass.const_expr(self.front_split):  # noqa: SIM102 - Static and runtime guards.
                                if target == self.ts:
                                    if (logical & 3) < 2:
                                        addr = base + row * 64 + (chunk ^ ((row >> 1) & 3)) * 16
                                    else:
                                        target = Int32(0)
                                        ztm = tbase + (row0 << 16) + self.z_col - 32 + chunk * 4
                            _store_z(packed, addr, ztm, target, self.ts)
                        else:
                            if i >= pop_start:
                                if cutlass.const_expr(self.borrow):
                                    tmp = (
                                        deferred[0, 0],
                                        deferred[1, 0],
                                        deferred[2, 0],
                                        deferred[3, 0],
                                        deferred[4, 0],
                                        deferred[5, 0],
                                        deferred[6, 0],
                                        deferred[7, 0],
                                    )
                                    # Every FIFO pop before the final drain
                                    # maps to the retired auxiliary TMEM tile.
                                    old_tm = tbase + (row0 << 16) + self.z_col + old * 8
                                    _store_z(tmp, base, old_tm, Int32(0), self.ts)
                                elif cutlass.const_expr(self.short_swap):
                                    tmp = (
                                        deferred[0, 0],
                                        deferred[1, 0],
                                        deferred[2, 0],
                                        deferred[3, 0],
                                        deferred[4, 0],
                                        deferred[5, 0],
                                        deferred[6, 0],
                                        deferred[7, 0],
                                    )
                                    old_tm = tbase + (row0 << 16) + self.z_col + old * 8
                                    old_addr = addr - (distance // 4) * _A_BYTES
                                    if cutlass.const_expr(distance % 4):
                                        old_addr = base + self.z_base + (old >> 2) * _A_BYTES + row * 128
                                        old_addr += (((old & 3) * 2) ^ (row & 7)) * 16
                                    _store_z(tmp, old_addr, old_tm, old // 4, self.ts)
                                elif cutlass.const_expr(self.ts_shift > 0):
                                    if cutlass.const_expr(self.share_x_scales and not split_load):  # noqa: SIM102 - Static guard.
                                        # The last FIFO pop on the penultimate panel
                                        # reuses a slot still read by the final MMA.
                                        if logical == self.fc1_steps * 3 - 4:
                                            final = tick + 1
                                            _wait(bar + self.acc_ready + (final & 3), (final >> 2) & 1)
                                            tcgen05_fence_after()
                                    h = old - self.ts_shift
                                    old_addr = base + self.z_base + (h >> 2) * _A_BYTES + row * 128
                                    old_addr += (((h & 3) * 2) ^ (row & 7)) * 16
                                    tmp = (
                                        deferred[0, 0],
                                        deferred[1, 0],
                                        deferred[2, 0],
                                        deferred[3, 0],
                                        deferred[4, 0],
                                        deferred[5, 0],
                                        deferred[6, 0],
                                        deferred[7, 0],
                                    )
                                    if cutlass.const_expr(self.front_bytes > 0):
                                        old_group = old
                                        if old_group < 16:
                                            old_addr = (
                                                base
                                                + row * 64
                                                + ((((old_group & 1) * 2) ^ ((row >> 1) & 3)) * 16)
                                            )
                                        _store_z(
                                            tmp,
                                            old_addr,
                                            tbase + (row0 << 16) + self.z_col + old * 8,
                                            old_group,
                                            14,
                                        )
                                    else:
                                        _store_z(
                                            tmp, old_addr, tbase + (row0 << 16) + self.z_col + old * 8, h, 12
                                        )
                                else:
                                    # On a quartet boundary a FIFO pop can target a
                                    # different physical column from the current panel.
                                    if cutlass.const_expr(not self.pair_fc1):
                                        old_addr = addr - (distance // 4) * _A_BYTES
                                    else:
                                        h = old
                                        old_addr = base + self.z_base + (h >> 2) * _A_BYTES + row * 128
                                        old_addr += (((h & 3) * 2) ^ (row & 7)) * 16
                                    st_shared_v4_u32(
                                        old_addr,
                                        deferred[0, 0],
                                        deferred[1, 0],
                                        deferred[2, 0],
                                        deferred[3, 0],
                                    )
                                    st_shared_v4_u32(
                                        old_addr ^ 16,
                                        deferred[4, 0],
                                        deferred[5, 0],
                                        deferred[6, 0],
                                        deferred[7, 0],
                                    )
                            if cutlass.const_expr(self.defer_strip):
                                if i == pop_start - 1:
                                    # We just released both accumulators of
                                    # the penultimate pair. The last pair
                                    # can complete without any more releases.
                                    # Its first ready signal retires X slot 2.
                                    final = tick + 1
                                    _wait(bar + self.acc_ready + (final & 3), (final >> 2) & 1)
                                    tcgen05_fence_after()
                                    last = self.overflow_group // 4 - self.ts
                                    dst = (
                                        base + last * _A_BYTES + row * 128 + (((1 + c) * 2) ^ (row & 7)) * 16
                                    )
                                    # The penultimate packet fills this strip.
                                    # Replace it and the tail without a full shift.
                                    for h in cutlass.range_constexpr(2):
                                        st_shared_v4_u32(
                                            dst ^ (16 * h),
                                            deferred[h * 4, packets - 2],
                                            deferred[h * 4 + 1, packets - 2],
                                            deferred[h * 4 + 2, packets - 2],
                                            deferred[h * 4 + 3, packets - 2],
                                        )
                                    for j in cutlass.range_constexpr(8):
                                        deferred[j, packets - 2] = deferred[j, packets - 1]
                                        deferred[j, packets - 1] = packed[j]
                                else:
                                    self._push_packet(deferred, packed, packets)
                            else:
                                self._push_packet(deferred, packed, packets)
                        pubg = logical
                        if i >= pop_start:
                            pubg = old
                        tile = pubg // 4
                        publish = (i < self.direct_panels) | ((i >= pop_start) & (tile < self.delayed))
                        publish = publish & ((c + 1 == right) | ((pubg + 1) % 4 == 0))
                    else:
                        deferred_start = panels - self.hold_panels
                        defer_count = self.hold_panels - 1 if self.early_z else self.hold_panels
                        if (i >= deferred_start) & (i < deferred_start + defer_count):
                            for b in cutlass.range_constexpr(packets - 1):
                                for j in cutlass.range_constexpr(8):
                                    deferred[j, b] = deferred[j, b + 1]
                            for j in cutlass.range_constexpr(8):
                                deferred[j, packets - 1] = packed[j]
                        else:
                            _store_z(packed, addr, ztm, logical // 4, self.ts)
                        publish = (c + 1 == right) | ((logical & 3) == 3)
                        publish = publish & (tile < self.delayed)
                    if publish:
                        _release_smem()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            _notify(bar + self.z_ready + tile, leader)
                else:
                    if cutlass.const_expr(self.out_int8):
                        if row0 < valid:
                            first_row = row0 + (lane & 15)
                            r_idx = Int64(begin + first_row)
                            col_q = i * self.down_n + c * 64 + (lane >> 4) * 16
                            blk = i * (self.down_n // 64) + c
                            out_base = mOut.iterator.toint()
                            out_sf_base = out_base + Int64(total_rows) * self.dim
                            write_pair_oai_int8_b64_bf16(
                                v,
                                Float32(1.0),
                                out_base + r_idx * self.dim + col_q,
                                out_sf_base + r_idx * 16 + blk * 2,
                                valid - first_row,
                                self.dim,
                                lane,
                            )
                    else:
                        first_row = row0 + (lane & 15)
                        col = i * self.down_n + c * 64 + (lane >> 4) * 16
                        out = mOut.iterator.toint() + (Int64(begin + first_row) * self.dim + col) * 2
                        rows = valid - first_row
                        if cutlass.const_expr(self.mask_out):
                            rows *= Int32(col < self.dim)
                        cols = Int32(64)
                        if cutlass.const_expr(self.inline_tail or (self.down128 and self.mask_out)):
                            # A partial 64-column group writes just its low half.
                            cols = self.dim - i * self.down_n - c * 64
                        _write_pair(v, prob0, prob1, out, rows, cols, self.dim, self.borrow, self.direct_down)

        if cutlass.const_expr(not hidden and self.down_tail):
            # WG0 owns columns 0..31 and WG1 owns 32..95. Any remaining
            # readers participate in the accumulator handoff only.
            tick = step + (self.fc2_steps - 1)
            slot = tick & (self.acc_slots - 1)
            _wait(bar + self.acc_ready + (tick & 3), (tick >> 2) & 1)
            tcgen05_fence_after()
            if wg < 2:
                tm = tbase + (row0 << 16) + slot * self.n + wg * 32
                tail_v = _read_16rows(tm)
                tcgen05_fence_before()
                with cute.arch.elect_one():
                    _notify(bar + self.acc_free + slot, leader)
                col0 = (self.fc2_steps - 1) * self.n + wg * 32
                part_row = row0 + (lane & 15)
                col1 = col0 + (lane >> 4) * 16
                dst = mOut.iterator.toint() + (Int64(begin + part_row) * self.dim + col1) * 2
                _write_pair(tail_v, prob0, prob1, dst, valid - part_row, 32 + wg * 32, self.dim)
            else:
                tcgen05_fence_before()
                with cute.arch.elect_one():
                    _notify(bar + self.acc_free + slot, leader)
        if cutlass.const_expr(hidden):
            if cutlass.const_expr(self.staged_tail):
                self._finish_fc1(base, tbase, bar, row0, row, wg, leader, step, deferred)
            elif cutlass.const_expr(self.early_z):
                # Only the final 96 quantized columns remain.
                _release_smem()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    _notify(bar + self.z_finish, leader)
            else:
                # The last accumulator-ready wait orders these stores after all
                # FC1 reads of X. The producer cannot reuse X before z_free.
                if cutlass.const_expr(self.gate_tail != 0 or self.down128):
                    # All warpgroups must finish reading the final
                    # accumulator before any lane reuses it for Z.
                    _asm(f"barrier.sync $0, {self.consumer_groups * 32};", "r", (warp & 3) + 1)
                    tcgen05_fence_after()
                if cutlass.const_expr(self.pair_fc1 or self.extended):
                    tid = _flush_tid()
                    row = tid & 127
                    row0 = tid & 96
                    wg = tid >> 7
                for b in cutlass.range_constexpr(packets):
                    g = self.order0[b] + wg * (self.order1[b] - self.order0[b])
                    g -= self.ts_shift
                    tile = g >> 2
                    chunk = (g & 3) * 2
                    addr = base + self.z_base + tile * _A_BYTES + row * 128 + (chunk ^ (row & 7)) * 16
                    if cutlass.const_expr(self.extended and self.order0[b] + 2 >= self.tail_start * 4):
                        group = g - self.tail_start * 4 - self.tail_sm
                        if group >= 0:
                            # Skip the live SFA and SFB columns.
                            col = self.down_n + group * 8 + Int32(group >= self.tail_groups) * _TAIL_GAP
                            self._flush_tmem(deferred, b, tbase + (row0 << 16) + col)
                        else:
                            if cutlass.const_expr(self.tail_sm > 0):  # noqa: SIM102 - Static and runtime guards.
                                if g >= self.tail_start * 4:
                                    offset = base + self.z_base + self.tail_start * _A_BYTES
                                    addr = offset + row * 64 + (chunk ^ ((row >> 1) & 3)) * 16
                            self._flush_shared(deferred, b, addr)
                    elif cutlass.const_expr(self.borrow and self.order0[b] < self.ts * 4):
                        dst = tbase + (row0 << 16) + self.z_col + g * 8
                        self._flush_tmem(deferred, b, dst)
                    else:
                        if cutlass.const_expr(self.gate_tail and b + 1 == packets):
                            if g < self.inter_dim // 32:
                                self._flush_shared(deferred, b, addr)
                        else:
                            self._flush_shared(deferred, b, addr)
                if cutlass.const_expr(self.borrow or self.extended):
                    _asm(
                        "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;",
                        "",
                    )
                _release_smem()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    _notify(bar + self.z_ready + self.delayed, leader)
